#include <math.h>
#include <torch/torch.h>
#include <torch/script.h>
#include <base/vmath.h>
// #include <fstream>
#include "Models.h"
#include "ProximalPolicyOptimization.h"
// #include <iostream>
#include <cstdlib>
#include <cstring>
#include "ModelManager.h"
#include "VolleyballRewards.h"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAGraph.h>
#include <torch/optim/schedulers/reduce_on_plateau_scheduler.h>

//#include <algorithm> // For std::for_each
//#include <execution> // For std::execution::par
//#include <future> // For std::async and std::future
#include <nvToolsExt.h>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;

static_assert(sizeof(ModelInputInputs) == 60 * sizeof(float));
static_assert(offsetof(ModelInputInputs, ball_direction) == 40 * sizeof(float));
int64_t n_in = sizeof(ModelInputInputs) / sizeof(float);
int64_t n_out = 7;
int64_t h_start = 1024; // 1024 256
int64_t h_lstm = 256; // 256
int64_t seq_len = 32;
int64_t lstm_layers = 1; // 1024 256
double std_dev = 0.35;
double learning_rate = 5e-5;
double actor_learning_rate = 1e-4;
double log_std_learning_rate = 0.00001;
double critic_learning_rate = 3e-4;
double lstm_learning_rate = 1e-4; // 1e-4
//double weight_decay = 0.0001;

int64_t mini_batch_size = 4096;
int64_t count_mini_batches = 1;
int64_t max_mini_batch_size = 8000; // 4096, 8192, 16384, 32768
int64_t ppo_epochs = 3;
// Keep discrete exploration active throughout the long training run.
constexpr double ent_coef = 1e-3;
//double min_ent_coef = 2e-3;
//double ent_decay_factor = 0.95;
double clip_param = 0.2; // Default: 0.2
float gamma = 0.99f; // Default: 0.99f Discount factor
float lambda = 0.95f; // GAE lambda

float old_models_train = 0.2f; // Percent of old models
int count_cached_old_models = 16;
static Volleyball::Matchmaking s_Pfsp;

int warmup_index = 0;

ActorCritic ac_update;
ActorCritic ac_work;
static ActorCritic anchor, challenger;
static torch::Tensor challengerH, challengerC;
static torch::Tensor anchorH, anchorC;
static torch::Tensor anchorRows, challengerRows;
static OpponentBatch opponents;
static bool batchOpponents = false;
std::shared_ptr<torch::optim::Adam> opt;
//std::shared_ptr<torch::optim::ReduceLROnPlateauScheduler> scheduler;

std::deque<ActorCritic> old_ac;
std::vector<int> old_bots_indexes;
std::vector<int> input_to_model_id;
torch::Tensor input_to_model_id_tensor_old_indexes;
torch::Tensor input_to_model_id_tensor_current_indexes;
bool graph_recorded = false;
bool graph_enabled = true;
bool graph_validating = false;
torch::Tensor graph_uniform, graph_std, graph_actions, graph_log_probs;
torch::Tensor pinned_observations, pinned_actions, pinned_aim_used;

// Tested CUDA Graphs and it produced numerical instability with XMP profile turned on. Turn XMP profile off and make sure the system is stable.
// Graph old model tensors
torch::Tensor graph_input_tensors,
			graph_h_input_tensors,
			graph_c_input_tensors;
// Graph current model tensors
torch::Tensor graph_main_input_tensor,
			graph_h_main_input_tensor,
			graph_c_main_input_tensor;
at::cuda::CUDAGraph graph;
at::cuda::CUDAStream graph_stream = at::cuda::getStreamFromPool();

VT states;
VT actions;
VT log_probs;
torch::Tensor h_lstm_states_saved;
torch::Tensor c_lstm_states_saved;
std::vector<float> rewards;
std::vector<bool> dones;
std::vector<bool> accumulation_resets;

// Cache LSTM states
torch::Tensor h_lstm_states;
torch::Tensor c_lstm_states;

static auto precision = torch::kF32; // kHalf kF32
static auto device = torch::kCUDA; // kCPU kCUDA

// Function to generate random hyperparameters
void generate_random_hyperparameters()
{
	// Random number generator
	std::random_device rd;
	std::mt19937 gen(rd());

	// Predefined set of learning rates
	std::array<double, 6> lr_set = {1e-6, 1e-5, 5e-5, 1e-4, 5e-4, 1e-3};
	std::array<int64_t, 3> epochs_set = {2, 4, 8};
	std::array<int64_t, 3> mini_batch_sizes_set = {4096, 8192, 16384};

	std::array<float, 3> gamma_set = {0.9f, 0.99f, 0.999f};
	std::array<double, 3> beta_set = {0.001, 0.01, 0.1};
	std::array<double, 3> clip_set = {0.1, 0.2, 0.3};

	std::uniform_int_distribution<> lr_dist(0, lr_set.size() - 1); // Learning rate range
	std::uniform_int_distribution<> gamma_dist(0, gamma_set.size() - 1); // Gamma range
	std::uniform_int_distribution<> beta_dist(0, beta_set.size() - 1); // Beta range
	std::uniform_int_distribution<> clip_dist(0, clip_set.size() - 1); // Clip parameter range
	std::uniform_int_distribution<> epochs_dist(0, epochs_set.size() - 1); // Epochs range
	std::uniform_int_distribution<> mini_batch_size_dist(0, mini_batch_sizes_set.size() - 1); // Batch size range

	//learning_rate = lr_set[lr_dist(gen)];
	//gamma = gamma_set[gamma_dist(gen)];
	//dbeta = beta_set[beta_dist(gen)];
	//clip_param = clip_set[clip_dist(gen)];
	ppo_epochs = epochs_set[epochs_dist(gen)];
	mini_batch_size = mini_batch_sizes_set[mini_batch_size_dist(gen)];

	return;
}

void ModelManager::ResetCUDAGraph()
{
	graph.reset();
	opponents = {};
	graph_recorded = false;
	warmup_index = 0;
	if(!input_to_model_id.empty())
	{
		// Convert input_to_model_id to a tensor for use in the graph
		auto options = torch::TensorOptions()
				       .dtype(torch::kInt32);
		torch::Tensor input_to_model_id_tensor = torch::from_blob(input_to_model_id.data(), {static_cast<int>(input_to_model_id.size())}, options).to(device, true);
		input_to_model_id_tensor_current_indexes = (input_to_model_id_tensor == -1).nonzero().flatten();
		input_to_model_id_tensor_old_indexes = (input_to_model_id_tensor != -1).nonzero().flatten();
	}
	else
	{
		input_to_model_id_tensor_current_indexes = torch::arange(0, count_bots, torch::kInt64).to(torch::kCUDA, true);
		input_to_model_id_tensor_old_indexes = torch::empty({0}, torch::kInt64).to(torch::kCUDA, true);
	}
	// std::cout << input_to_model_id_tensor_current_indexes << std::endl;
	// std::cout << input_to_model_id_tensor_old_indexes << std::endl;

	if(is_training)
	{
		if(batchOpponents && !old_bots_indexes.empty())
		{
			std::vector<ActorCritic> bots;
			for(int row : old_bots_indexes)
				bots.push_back(old_ac.at(input_to_model_id.at(row)));
			opponents.Pack(bots, device);
		}
		int old_models_count = (int)old_bots_indexes.size();
		graph_input_tensors = torch::empty({old_models_count, n_in}, torch::kCUDA);
		graph_h_input_tensors = torch::zeros({lstm_layers, old_models_count, h_lstm}, torch::kCUDA);
		graph_c_input_tensors = torch::zeros({lstm_layers, old_models_count, h_lstm}, torch::kCUDA);
	}
	int current_models_count = count_bots - old_bots_indexes.size();
	graph_main_input_tensor = torch::empty({current_models_count, n_in}, torch::kCUDA);
	graph_h_main_input_tensor = torch::zeros({lstm_layers, current_models_count, h_lstm}, torch::kCUDA);
	graph_c_main_input_tensor = torch::zeros({lstm_layers, current_models_count, h_lstm}, torch::kCUDA);
	if(is_training)
	{
		graph_uniform = torch::empty({current_models_count, 7}, torch::kCUDA);
		graph_std = ac_update->log_std_.detach().exp().to(device);
		graph_actions = torch::empty({count_bots, 5}, torch::kCUDA);
		graph_log_probs = torch::zeros({count_bots, 2}, torch::kCUDA);
		auto pinned = torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat32).pinned_memory(true);
		pinned_observations = torch::empty({count_bots, n_in}, pinned);
		pinned_actions = torch::empty({count_bots, 5}, pinned);
		pinned_aim_used = torch::empty({count_bots, 1}, pinned);
	}
}

double ModelManager::AimStd(int axis) const
{
	const auto values = ac_update->log_std_.detach();
	return (axis < 0 ? values.mean() : values.select(0, axis)).exp().item<double>();
}

void ModelManager::ApplySchedule()
{
	torch::NoGradGuard guard;
	ac_update->log_std_.clamp_(std::log(0.08), std::log(0.35));
}

ModelManager::ModelManager(bool is_training, std::string train_folder, size_t batch_size, size_t count_players, uint64_t seed) :
	batch_size(batch_size), iReplaysPerBot(batch_size / count_players), count_bots(count_players)
{
	this->is_training = is_training;
	this->train_folder = train_folder;
	s_Pfsp = Volleyball::Matchmaking{};
	const char *pfsp = std::getenv("DDNET_NN_PFSP");
	s_Pfsp.Enabled = !pfsp || std::string(pfsp) != "0";

	printf("CUDA is available: %d\n", torch::cuda::is_available());

	torch::manual_seed(seed);

	ac_update->Initialize(n_in, n_out, h_start, h_lstm, lstm_layers, std_dev);
	ac_work->Initialize(n_in, n_out, h_start, h_lstm, lstm_layers, std_dev);
	const char *graph_flag = std::getenv("DDNET_NN_CUDA_GRAPH");
	graph_enabled = !graph_flag || std::strcmp(graph_flag, "0") != 0;
	const char *precision_flag = std::getenv("DDNET_NN_BF16");
	if(precision_flag && std::strcmp(precision_flag, "1") == 0)
	{
		int gpu = 0;
		cudaDeviceProp prop{};
		const bool supported = cudaGetDevice(&gpu) == cudaSuccess &&
			cudaGetDeviceProperties(&prop, gpu) == cudaSuccess && prop.major >= 8;
		ac_update->BFloat16Heads = ac_work->BFloat16Heads = supported;
		std::cout << (supported ? "BF16 linear layers enabled" : "BF16 unavailable on this GPU; using FP32") << std::endl;
	}


	const char *batch = std::getenv("DDNET_NN_BATCH_OPPONENTS");
	batchOpponents = is_training && lstm_layers == 1 && !ac_work->BFloat16Heads &&
		(!batch || std::strcmp(batch, "0") != 0);

	h_lstm_states_saved = torch::zeros({lstm_layers, count_bots, h_lstm}, torch::kCUDA);
	c_lstm_states_saved = torch::zeros({lstm_layers, count_bots, h_lstm}, torch::kCUDA);

	ResetAllBotsMemory();
	ResetCUDAGraph();

	// Global Speedups
	// Produce nondetermenistic behavior even on the same gpu
	// Enable optimized cuDNN algorithms, works best with non-fluxuating input size, perfect for RL
	// https://discuss.pytorch.org/t/what-does-torch-backends-cudnn-benchmark-do/5936
	at::globalContext().setBenchmarkCuDNN(true);

	//// Use float32 tensor cores on Ampere GPUs, less precision for ~7x speedup
	//// https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
	//at::globalContext().setAllowTF32CuBLAS(true);
	//at::globalContext().setAllowTF32CuDNN(true);

	//// Used FP16 mixed precision
	//// https://pytorch.org/docs/stable/notes/cuda.html#reduced-precision-reduction-in-fp16-gemms
	//at::globalContext().setAllowFP16ReductionCuBLAS(true);

	ac_update->to(precision);

	// Initialize the Adam optimizer with the parameter group
	if(is_training)
	{
		std::vector<torch::optim::OptimizerParamGroup> param_groups;

		param_groups.push_back(torch::optim::OptimizerParamGroup({ac_update->actor_network->parameters()},
			std::make_unique<torch::optim::AdamOptions>(actor_learning_rate)));
		param_groups.push_back(torch::optim::OptimizerParamGroup({ac_update->critic_network->parameters()},
			std::make_unique<torch::optim::AdamOptions>(critic_learning_rate)));
		param_groups.push_back(torch::optim::OptimizerParamGroup({ac_update->log_std_},
			std::make_unique<torch::optim::AdamOptions>(log_std_learning_rate)));
		param_groups.push_back(torch::optim::OptimizerParamGroup({ac_update->lstm->parameters()},
			std::make_unique<torch::optim::AdamOptions>(lstm_learning_rate)));

		opt = std::make_shared<torch::optim::Adam>(param_groups);
		// scheduler = std::make_shared<torch::optim::ReduceLROnPlateauScheduler>(*opt, /* mode */ torch::optim::ReduceLROnPlateauScheduler::max, /* factor */ 0.5, /* patience */ 10);
		opt->param_groups()[0].options().set_lr(actor_learning_rate);
		opt->param_groups()[1].options().set_lr(critic_learning_rate);
		if(opt->param_groups().size() >= 3)
		{
			opt->param_groups()[2].options().set_lr(log_std_learning_rate);
		}
		if(opt->param_groups().size() >= 4)
		{
			opt->param_groups()[3].options().set_lr(lstm_learning_rate);
		}
	}

	//for(auto &param_group : opt->param_groups())
	//{
	//	std::cout << param_group.options().get_lr() << std::endl;
	//	if(param_group.options().get_lr() == actor_learning_rate)
	//	{
	//		printf("Setting\n");
	//		param_group.options().set_lr(actor_learning_rate / 3.);
	//		printf("Setted\n");
	//	}

	//	if(param_group.options().get_lr() == critic_learning_rate)
	//	{
	//		printf("Setting\n");
	//		param_group.options().set_lr(critic_learning_rate / 3.);
	//		printf("Setted\n");
	//	}

	//	/*if(param_group.options().get_lr() == log_std_learning_rate)
	//	{
	//		printf("Setting\n");
	//		param_group.options().set_lr(log_std_learning_rate);
	//		printf("Setted\n");
	//	}*/
	//}
	//Sleep(7000);
	ac_update->to(device);
	ac_work->to(device);
	//Sleep(7000);
	// opt(ac->parameters(), 1e-3);
	ac_update->train(is_training);
	ApplySchedule();
	printf("Copying...\n");
	try
	{
		ac_work->copy_from(ac_update.get());
		//*opt_work = *opt_update->load(;
	}
	catch(const std::exception &e)
	{
		std::cout << "ac_work->copy_from crashed with reason: " << e.what() << std::endl;
		system("PAUSE");
		exit(1);
	}
	printf("Copied.\n");
	if(ac_update->is_training())
	{
		PPO::Initilize(batch_size, count_bots, n_in, lstm_layers, h_lstm, seq_len);
		//int botes = count_bots - old_bots_indexes.size();
		//ac_work->presample_normal((batch_size / botes) * 1.5, botes);
		std::cout << "Learning rate: " << learning_rate
		     << " Actor learning rate: " << actor_learning_rate
		     << " Critic learning rate: " << critic_learning_rate
			<< " Gamma: " << gamma
			<< " Lambda: " << lambda
			<< " Entropy coefficient: " << ent_coef
		    << " Standard deviation: " << gamma
			<< " clip_param: " << clip_param
			<< " Epochs: " << ppo_epochs
			<< " Mini batch size: " << mini_batch_size << std::endl;
		std::cout << "actor_network: " << ac_update->actor_network << std::endl;
		std::cout << "critic_network: " << ac_update->critic_network << std::endl;
	}
	//at::cuda::setCurrentCUDAStream(myStream);
}

//bool DeleteOldestPreviousModel()
//{
//
//}

// Function to compare files by their last modification time
bool compare_by_modification_time(const fs::directory_entry &a, const fs::directory_entry &b)
{
	return fs::last_write_time(a) > fs::last_write_time(b);
}

bool ModelManager::ResetBotMemory(int bot_id)
{

	h_lstm_states.select(1, bot_id).zero_();
	c_lstm_states.select(1, bot_id).zero_();

	return true;
}

bool ModelManager::ResetAllBotsMemory()
{
	h_lstm_states = torch::zeros({lstm_layers, count_bots, h_lstm}, torch::kCUDA);
	c_lstm_states = torch::zeros({lstm_layers, count_bots, h_lstm}, torch::kCUDA);

	return true;
}

void ModelManager::PrepareAnchor(const std::string &source)
{
	torch::NoGradGuard guard;
	const auto prefix = train_folder + "/models/anchor";
	const auto previous = source + "/models/anchor";
	if(!source.empty() && fs::exists(previous + "_v3.txt"))
	{
		std::ifstream meta(previous + "_v3.txt");
		if(!(meta >> AnchorStep) || AnchorStep < 0)
			throw std::runtime_error("Invalid volleyball anchor step");
		fs::copy_file(previous + "_model.pt", prefix + "_model.pt");
	}
	else
	{
		AnchorStep = TrainingStep;
		torch::save(ac_update, prefix + "_model.pt");
	}
	anchor = ActorCritic();
	anchor->Initialize(n_in, n_out, h_start, h_lstm, lstm_layers, std_dev);
	torch::load(anchor, prefix + "_model.pt");
	anchor->eval();
	anchor->BFloat16Heads = ac_work->BFloat16Heads;
	anchor->to(device);
	std::ofstream meta(prefix + "_v3.txt");
	if(!(meta << AnchorStep << std::endl))
		throw std::runtime_error("Cannot save volleyball anchor metadata");
}

void ModelManager::Archive(const std::string &file)
{
	torch::save(ac_update, train_folder + "/models/" + file);
}

void ModelManager::LoadChallenger(const std::string &file)
{
	torch::NoGradGuard guard;
	challenger = ActorCritic();
	challenger->Initialize(n_in, n_out, h_start, h_lstm, lstm_layers, std_dev);
	torch::load(challenger, train_folder + "/models/" + file);
	challenger->eval();
	challenger->BFloat16Heads = ac_work->BFloat16Heads;
	challenger->to(device);
	ChallengerFile = file;
}

void ModelManager::SetLeagueOpponent(const std::string &file)
{
	// This actor runs outside the CUDA graph and is separate from PPO weights.
	torch::NoGradGuard guard;
	torch::load(anchor, train_folder + "/models/" + file);
	anchor->to(device);
	anchor->eval();
}

void ModelManager::ObservePoint(int oldBot, bool learnerWon)
{
	const int index = input_to_model_id.at(oldBot);
	s_Pfsp.Records[s_Pfsp.Cache.at(index)].Add(learnerWon, TrainingStep);
}

void ModelManager::ResetAnchor()
{
	if(!anchorRows.defined())
	{
		auto courts = torch::arange(EvaluationCourts, torch::TensorOptions().device(device).dtype(torch::kLong));
		challengerRows = courts * 2 + courts.remainder(2);
		anchorRows = courts * 2 + (courts + 1).remainder(2);
	}
	anchorH = torch::zeros({lstm_layers, EvaluationCourts, h_lstm}, device);
	anchorC = torch::zeros_like(anchorH);
	challengerH = torch::zeros_like(anchorH);
	challengerC = torch::zeros_like(anchorH);
}

bool ModelManager::LoadModels(std::string folder_path, std::string main_model_name, bool load_previous)
{
	if(!fs::exists(folder_path))
	{
		std::cerr << "The folder '" << folder_path << "' does not exist." << std::endl;
		return false;
	}

	std::ifstream meta(folder_path + "\\models\\" + main_model_name + "_v3.txt");
	if(!(meta >> TrainingStep) || TrainingStep < 0)
	{
		std::cerr << "Expected a volleyball v3 checkpoint (60 observations). Start training with DDNET_NN_RESUME=fresh." << std::endl;
		return false;
	}
	const auto weights = folder_path + "/models/" + (ChallengerFile.empty() ? main_model_name + "_model.pt" : ChallengerFile);
	torch::load(ac_update, weights);
	// V3 checkpoints may contain a frozen parameter in the existing third Adam group.
	ac_update->log_std_.set_requires_grad(is_training);
	if(is_training)
	{
		torch::load(*opt, folder_path + "\\models\\" + main_model_name + "_optimizer.pt");
	}

	std::cout << "Main model loaded path: " << weights << std::endl;

	ApplySchedule();
	if(is_training)
		graph_std.copy_(ac_update->log_std_.detach().exp());
	if(is_training && load_previous)
	{
		std::string previous_models_folder = folder_path + "\\models\\previous";
		std::string new_models_folder = train_folder + "\\models\\previous";

		// Check if the folder exists
		if(!fs::exists(previous_models_folder))
		{
			std::cerr << "The folder '" << previous_models_folder << "' does not exist." << std::endl;
			return false;
		}

		// Iterate over all files in the folder
		for(const auto &entry : fs::directory_iterator(previous_models_folder))
		{
			std::string model_filename = entry.path().filename().string();
			std::string model_path = previous_models_folder + "\\" + model_filename;
			std::string new_model_path = new_models_folder + "\\" + model_filename;
			// Check if the file is a regular file and has a .pt extension
			if(entry.is_regular_file() && entry.path().extension() == ".pt")
			{
				fs::copy_file(model_path, new_model_path);
			}
		}

		// Defer the cache until both checkpoint directories and ratings are restored.
	}
	if(is_training)
		s_Pfsp.Load(folder_path + "/models");

	if(is_training)
	{
		opt->param_groups()[0].options().set_lr(actor_learning_rate); // Actor
		opt->param_groups()[1].options().set_lr(critic_learning_rate); // Critic
		if(opt->param_groups().size() >= 3)
		{
			opt->param_groups()[2].options().set_lr(log_std_learning_rate); // Log Std
		}
		if(opt->param_groups().size() >= 4)
		{
			opt->param_groups()[3].options().set_lr(lstm_learning_rate); // LSTM
		}
		/*opt->param_groups().push_back(torch::optim::OptimizerParamGroup({ac_update->lstm->parameters()},
			std::make_unique<torch::optim::AdamOptions>(lstm_learning_rate)));*/
	}

	try
	{
		ac_work->copy_from(ac_update.get());
		//*opt_work = *opt_update->load(;
	}
	catch(const std::exception &e)
	{
		std::cout << "ac_work->copy_from crashed with reason: " << e.what() << std::endl;
		system("PAUSE");
		exit(1);
	}

	return true;
}

bool ModelManager::ReloadCachedModels()
{
	if(is_training)
	{
		std::string previous_models_folder = train_folder + "\\models\\previous";

		// Check if the folder exists
		if(!fs::exists(previous_models_folder))
		{
			std::cerr << "The folder '" << previous_models_folder << "' does not exist." << std::endl;
			system("PAUSE");
			exit(1);
			return false;
		}

		old_ac.clear();

		s_Pfsp.Cache.clear();
		const auto root = train_folder + "/models/";
		std::vector<std::string> files;
		for(const std::string dir : {"previous/", "rated/"})
			if(fs::is_directory(root + dir))
				for(const auto &entry : fs::directory_iterator(root + dir))
					if(entry.is_regular_file() && entry.path().extension() == ".pt")
						files.push_back(dir + entry.path().filename().string());
		std::sort(files.begin(), files.end());
		std::shuffle(files.begin(), files.end(), s_Pfsp.Rng);
		// Keep the champion and latest challenger in the 16-model GPU cache.
		for(const auto &name : {LeagueRecent, LeagueLeader})
		{
			auto it = std::find(files.begin(), files.end(), name);
			if(it != files.end())
				std::rotate(files.begin(), it, it + 1);
		}
		for(const auto &file : files)
		{
			const auto model_path = root + file;
			s_Pfsp.Cache.push_back(file);
			ActorCritic old_model;
			old_model->Initialize(n_in, n_out, h_start, h_lstm, lstm_layers, std_dev);
			// Only the selected, packed actor weights need GPU memory during rollouts.
			torch::load(old_model, model_path, batchOpponents ? torch::kCPU : device);
			old_model->eval();
			old_model->BFloat16Heads = ac_work->BFloat16Heads;
			if(!batchOpponents)
				old_model->to(device);
			old_ac.push_back(old_model);
			if(old_ac.size() == count_cached_old_models)
			{
				break;
			}
		}

		if(!old_ac.empty())
		{
			ReassignOldModels();
		}

		std::cout << "Number of old models reloaded: " << old_ac.size() << std::endl;
	}

	return true;
}

// Helper function for old model batch processing
torch::Tensor process_old_model_batch(torch::Tensor outputs)
{
	// Split tensor components
	//printf("000\n");
	auto angle_logits = outputs.slice(1, 0, 2);
	auto dir_logits = outputs.slice(1, 2, 5);
	auto hook_logits = outputs.slice(1, 5, 6);
	auto hammer_logits = outputs.slice(1, 6, 7);
	//printf("111\n");
	// Process deterministically
	auto angles = torch::tanh(angle_logits);
	auto directions = torch::argmax(dir_logits, 1).unsqueeze(1);
	//printf("222\n");

	auto hooks = hook_logits > 0;
	//printf("333\n");

	auto hammers = hammer_logits > 0;
	//printf("444\n");

	//std::cout << directions.sizes() << std::endl;
	//std::cout << hooks.sizes() << std::endl;
	//std::cout << hammers.sizes() << std::endl;

	return torch::cat({angles,
				    directions.to(torch::kFloat32),
				    hooks.to(torch::kFloat32),
				    hammers.to(torch::kFloat32)},
		1);
}

// Fresh uniform inputs are generated before every replay, including the first.
static torch::Tensor SampleActions(const torch::Tensor &logits, const torch::Tensor &uniform, const torch::Tensor &stddev)
{
	auto normal = (-2.f * uniform.slice(1, 0, 2).clamp_min(1.e-7).log()).sqrt() *
		(uniform.slice(1, 2, 4) * (2.f * M_PI)).cos();
	auto aim = logits.slice(1, 0, 2).tanh() + stddev * normal;
	auto cdf = logits.slice(1, 2, 5).softmax(1).cumsum(1).slice(1, 0, 2);
	auto direction = (uniform.slice(1, 4, 5) >= cdf).sum(1, true).to(torch::kFloat32);
	auto buttons = (uniform.slice(1, 5, 7) < logits.slice(1, 5, 7).sigmoid()).to(torch::kFloat32);
	return torch::cat({aim, direction, buttons}, 1);
}

std::vector<ModelOutput> ModelManager::Decide(
	std::vector<ModelInputInputs> &input_inputs,
	double &time_pre_forward,
	double &time_forward,
	double &time_normal,
	double &time_to_cpu,
	double &time_process_last,
	bool validating)
{
	std::chrono::high_resolution_clock::time_point now;
	auto measure_time = std::chrono::high_resolution_clock::now();

	// Turn off gradient calculation
	torch::NoGradGuard no_grad;

	std::vector<ModelOutput> outputs;

	if(input_inputs.empty())
		return outputs;
	const auto rows = static_cast<int64_t>(input_inputs.size());
	torch::Tensor hostActions;
	if(!is_training)
	{
		TORCH_CHECK(rows <= count_bots, "Too many active volleyball bots");
		auto state = torch::from_blob(input_inputs.data(), {rows, n_in}, torch::kFloat32).to(device);
		auto [logits, h, c] = ac_work->actor_forward(state,
			h_lstm_states.narrow(1, 0, rows).contiguous(),
			c_lstm_states.narrow(1, 0, rows).contiguous());
		h_lstm_states.narrow(1, 0, rows).copy_(h);
		c_lstm_states.narrow(1, 0, rows).copy_(c);
		hostActions = process_old_model_batch(logits).cpu();
	}
	else
	{
		TORCH_CHECK(rows == count_bots, "Training court count changed during rollout");
		if(graph_validating != validating)
		{
			ResetCUDAGraph();
			graph_validating = validating;
		}
		std::memcpy(pinned_observations.data_ptr<float>(), input_inputs.data(), rows * sizeof(ModelInputInputs));
		// Replay owns this per-decision tensor. Only the pinned host staging is reused.
		auto state = pinned_observations.to(device, true);
		graph_main_input_tensor.copy_(state.index_select(0, input_to_model_id_tensor_current_indexes), true);
		graph_h_main_input_tensor.copy_(h_lstm_states.index_select(1, input_to_model_id_tensor_current_indexes), true);
		graph_c_main_input_tensor.copy_(c_lstm_states.index_select(1, input_to_model_id_tensor_current_indexes), true);
		h_lstm_states_saved = h_lstm_states.clone();
		c_lstm_states_saved = c_lstm_states.clone();

		if(!old_bots_indexes.empty())
		{
			graph_input_tensors.copy_(state.index_select(0, input_to_model_id_tensor_old_indexes), true);
			graph_h_input_tensors.copy_(h_lstm_states.index_select(1, input_to_model_id_tensor_old_indexes), true);
			graph_c_input_tensors.copy_(c_lstm_states.index_select(1, input_to_model_id_tensor_old_indexes), true);
		}
		if(!validating)
			graph_uniform.uniform_(0, 1);
		const auto forwardStart = std::chrono::high_resolution_clock::now();
		time_pre_forward = std::chrono::duration<double, std::milli>(forwardStart - measure_time).count();

		auto forward = [&] {
			auto [logits, h, c] = ac_work->actor_forward(graph_main_input_tensor, graph_h_main_input_tensor, graph_c_main_input_tensor);
			auto sampled = validating ? process_old_model_batch(logits) : SampleActions(logits, graph_uniform, graph_std);
			graph_actions.index_copy_(0, input_to_model_id_tensor_current_indexes, sampled);
			// Evaluation courts occupy the first rows of both the full and current batches.
			const auto evalRows = std::min<int64_t>(2 * EvaluationCourts, logits.size(0));
			graph_actions.narrow(0, 0, evalRows).copy_(process_old_model_batch(logits.narrow(0, 0, evalRows)));
			if(!validating)
				graph_log_probs.index_copy_(0, input_to_model_id_tensor_current_indexes, ac_work->LogProbParts(logits, sampled));
			h_lstm_states.index_copy_(1, input_to_model_id_tensor_current_indexes, h);
			c_lstm_states.index_copy_(1, input_to_model_id_tensor_current_indexes, c);
			if(!opponents.Head.empty())
			{
				auto [scores, nextH, nextC] = opponents.Forward(graph_input_tensors, graph_h_input_tensors, graph_c_input_tensors);
				graph_actions.index_copy_(0, input_to_model_id_tensor_old_indexes, process_old_model_batch(scores));
				h_lstm_states.index_copy_(1, input_to_model_id_tensor_old_indexes, nextH);
				c_lstm_states.index_copy_(1, input_to_model_id_tensor_old_indexes, nextC);
				return;
			}
			for(size_t i = 0; i < old_bots_indexes.size(); ++i)
			{
				auto [opponentLogits, opponentH, opponentC] = old_ac[input_to_model_id[old_bots_indexes[i]]]->actor_forward(
					graph_input_tensors.narrow(0, i, 1), graph_h_input_tensors.narrow(1, i, 1).contiguous(),
					graph_c_input_tensors.narrow(1, i, 1).contiguous());
				graph_actions.narrow(0, old_bots_indexes[i], 1).copy_(process_old_model_batch(opponentLogits));
				h_lstm_states.narrow(1, old_bots_indexes[i], 1).copy_(opponentH);
				c_lstm_states.narrow(1, old_bots_indexes[i], 1).copy_(opponentC);
			}
		};
		if(!graph_enabled || warmup_index < 3)
		{
			forward();
			if(graph_enabled)
				++warmup_index;
		}
		else
		{
			if(!graph_recorded)
			{
				// Input staging and warm-up ran on the caller's stream.
				c10::cuda::getCurrentCUDAStream().synchronize();
				torch::StreamGuard guard{graph_stream};
				graph.capture_begin();
				forward();
				graph.capture_end();
				graph_recorded = true;
			}
			graph.replay();
		}
		const auto downloadStart = std::chrono::high_resolution_clock::now();
		time_forward = std::chrono::duration<double, std::milli>(downloadStart - forwardStart).count();
		time_normal = 0.; // Sampling is included in the graph submission above.
		if(!validating)
		{
			states.push_back(state);
			actions.push_back(graph_actions.clone());
			log_probs.push_back(graph_log_probs.clone());
		}
		// Reuse the uploaded observations and merge league actions before the
		// single download. League policies and memory can change between replays.
		if(RatingActive)
		{
			auto play = [&](ActorCritic &policy, const torch::Tensor &rows, torch::Tensor &memoryH, torch::Tensor &memoryC) {
				auto [scores, nextH, nextC] = policy->actor_forward(state.index_select(0, rows), memoryH, memoryC);
				memoryH = nextH;
				memoryC = nextC;
				graph_actions.index_copy_(0, rows, process_old_model_batch(scores));
			};
			play(anchor, anchorRows, anchorH, anchorC);
			play(ChallengerFile.empty() ? ac_work : challenger, challengerRows, challengerH, challengerC);
		}
		pinned_actions.copy_(graph_actions, true);
		c10::cuda::getCurrentCUDAStream().synchronize();
		hostActions = pinned_actions;
		const auto downloaded = std::chrono::high_resolution_clock::now();
		time_to_cpu = std::chrono::duration<double, std::milli>(downloaded - downloadStart).count();
		measure_time = downloaded;
	}
	outputs.reserve(input_inputs.size());
	auto a = hostActions.accessor<float, 2>();
	for(size_t i = 0; i < input_inputs.size(); ++i)
	{
		const float x = a[i][0], y = a[i][1];
		const float len = std::sqrt(x*x + y*y);
		ModelOutput output;
		output.angle = len > 1e-7f ? vec2(x / len, y / len) : vec2(1.f, 0.f);
		output.direction = static_cast<int>(a[i][2]) - 1;
		output.hook = a[i][3] > 0.5f;
		output.hammer = a[i][4] > 0.5f;
		outputs.push_back(output);
	}
	now = std::chrono::high_resolution_clock::now();
	time_process_last = std::chrono::duration<double>(now - measure_time).count() * 1000.;
	return outputs;
}

void ModelManager::Reward(float reward, bool reset_accumulation, bool done, bool aimUsed)
{
	//float don = (float)done;
	if(!ac_work->is_training())
	{
		return;
	}
	// Decide synchronizes the previous pinned transfers before the next decision.
	TORCH_CHECK(rewards.size() < static_cast<size_t>(count_bots), "Too many bot rewards");
	pinned_aim_used.data_ptr<float>()[rewards.size()] = aimUsed ? 1.f : 0.f;
	rewards.push_back(reward);
	accumulation_resets.push_back(reset_accumulation);
	dones.push_back(done);

	return;
}

void ModelManager::ErasePlayerReplays(int id)
{
	if(!ac_work->is_training())
	{
		return;
	}

	PPO::erase_player_replays(id);

	return;
}

void ModelManager::SaveReplays(bool& is_full)
{
	//printf("SaveReplays\n");
	if(!ac_work->is_training())
	{
		return;
	}

	if(rewards.size())
	{
		try
		{
			//printf("1\n");

			// Create a vector of indices to keep (excluding old_bots_indexes)
			std::vector<bool> mask;
			int bots_indexes_counter = 0;
			for(size_t i = 0; i < rewards.size(); i++)
			{
				if(bots_indexes_counter < old_bots_indexes.size() && i == old_bots_indexes[bots_indexes_counter])
				{
					mask.push_back(0);
					bots_indexes_counter += 1;
				}
				else
				{
					mask.push_back(i >= 2 * EvaluationCourts);
				}
			}

			// Reassign to new model after completion
			//for(size_t i = 0; i < dones.size() && old_ac.size(); i++)
			//{
			//	if(dones[i] && input_to_model_id[i] != -1)
			//	{
			//		input_to_model_id[i] = static_cast<int>(round(random_float() * (float)(old_ac.size() - 1))); // Assign to old model
			//	}
			//}
			//printf("2\n");
			//std::cout << states[0].sizes() << std::endl;
			//std::cout << actions[0].sizes() << std::endl;
			//std::cout << log_probs[0].sizes() << std::endl;

			TORCH_CHECK(rewards.size() == static_cast<size_t>(count_bots), "Incomplete bot rewards");
			auto used = pinned_aim_used.to(device, true);
			auto oldLogProb = ActorCriticImpl::MaskedLogProb(log_probs[0], used > 0);
			// Pack both columns together so episode filtering and LSTM shuffling preserve alignment.
			auto policyRecord = torch::cat({oldLogProb, used}, 1);
			PPO::save_replay(states[0], actions[0], policyRecord, h_lstm_states_saved, c_lstm_states_saved, rewards, accumulation_resets, dones, mask, is_full);
			//printf("7\n");

		}
		catch(const std::exception &e)
		{
			std::cout << "PPO::save_replay crashed with reason: " << e.what() << std::endl;
			throw;
		}
		
	}

	states.clear();
	actions.clear();
	rewards.clear();
	accumulation_resets.clear();
	dones.clear();
	
	log_probs.clear();
	//returns.clear();
	//values.clear();

	return;
}

bool ModelManager::IsOldModel(int bot_id)
{
	if(old_ac.empty())
	{
		return false;
	}


	return input_to_model_id[bot_id] != -1;
}

void ModelManager::ReassignOldModels()
{
	old_bots_indexes.clear();
	for(int team_id = EvaluationCourts; team_id < std::min(count_bots / 2, EvaluationCourts + (int)(old_models_train * count_bots)); ++team_id)
	{
		float rande = random_float();
		if(rande < 0.5f)
			old_bots_indexes.push_back(team_id * 2);
		else
			old_bots_indexes.push_back(team_id * 2 + 1);
	}

	// Track which inputs belong to old models and which belong to the current model
	input_to_model_id.assign(count_bots, -1); // -1 means current model
	const auto probabilities = s_Pfsp.Probabilities(TrainingStep);
	std::discrete_distribution<int> opponent(probabilities.begin(), probabilities.end());
	if(TrainingStep % 10 == 0)
		s_Pfsp.Save(train_folder + "/models", TrainingStep);
	for(size_t i = 0; i < old_bots_indexes.size(); ++i)
	{
		input_to_model_id[old_bots_indexes[i]] = opponent(s_Pfsp.Rng);
	}

	
	ResetCUDAGraph();

	return;
}

double ModelManager::GetEntropyCoefficient()
{
	return ent_coef;
}

size_t ModelManager::GetCountEpisodes()
{
	return PPO::count_of_episodes();
}

void ModelManager::Update(double avg_reward, bool cache_model, bool &updated,
	NNStats& stats)
{
	// Update.
	if(!ac_work->is_training())
	{
		return;
	}
	
	//printf("UPDATING111\n");
	static double episodes_processed = 0;
	//cout << "All: " << PPO::count_of_episodes() << endl;
	int count_replays = PPO::count_of_replays();
	bool is_new_count_mini_batch_size = false;
	
	auto processed = PPO::count_of_episodes() * ((double)(count_replays - count_replays % (mini_batch_size * count_mini_batches)) / (double)count_replays);
	episodes_processed += processed;

	//scheduler->step(avg_reward);

	try
	{
		PPO::update(ac_update, ac_work, opt, rewards.size(), ppo_epochs,
			mini_batch_size, count_mini_batches, ent_coef, gamma, lambda, device,
			stats,
			clip_param);
	}
	catch(const std::exception &e)
	{
		std::cout << "PPO::update crashed with reason: " << e.what() << std::endl;
		system("PAUSE");
		exit(1);
	}

	/*ent_coef -=  (1e-2 - min_ent_coef) / 300.;
	ent_coef = std::max(min_ent_coef, ent_coef);*/

	++TrainingStep;
	ApplySchedule();
	if(cache_model)
	{
		ReloadCachedModels();
	}
	else if(!old_ac.empty())
	{
		ReassignOldModels();
	}

	if(old_ac.empty())
		ResetCUDAGraph();
	ResetAllBotsMemory();

	//int botes = count_bots - old_bots_indexes.size();
	//ac_work->presample_normal((batch_size / botes) * 1.5, botes);

	ac_work->copy_from(ac_update.get());
	//std::cout << ac_work->is_training() << std::endl;
	//std::cout << old_ac[0]->is_training() << std::endl;
	updated = true;
}

void ModelManager::Save(std::string filename)
{
	torch::save(ac_update, filename + "_model.pt");
	torch::save(*opt, filename + "_optimizer.pt");
	std::ofstream meta(filename + "_v3.txt");
	if(!(meta << TrainingStep << std::endl))
		throw std::runtime_error("Cannot write training schedule");
}

size_t ModelManager::GetCountOfReplays()
{
	return PPO::count_of_replays();
}

double ModelManager::GetLearningRate()
{
	return learning_rate;
}

double ModelManager::GetCurrentLearningRate()
{
	double lr = 0;
	for(auto &group : opt->param_groups())
	{
		lr = group.options().get_lr();
		break;
	}
	return lr;
}

int64_t ModelManager::GetMiniBatchSize()
{
	return mini_batch_size;
}

int64_t ModelManager::GetCountPPOEpochs()
{
	return ppo_epochs;
}

bool ModelManager::IsTraining()
{
	return ac_work->is_training();
}
