#pragma once

#include <chrono>
#include <iostream>
#include <torch/torch.h>
#include <torch/script.h>
#include <math.h>
#include <ctime>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/utils.h>

// Add a small epsilon for numerical stability
constexpr float EPSILON = 1e-7;

// Network model for Proximal Policy Optimization on Incy Wincy.
struct ActorCriticImpl : public torch::nn::Module 
{
	int64_t n_in, n_out, h_lstm;

	torch::nn::LSTM lstm = nullptr;

    // Actor.
    torch::nn::Sequential actor_network;
    //torch::Tensor mu_;
    torch::Tensor log_std_;

    // Critic.
    torch::nn::Sequential critic_network;

	ActorCriticImpl()
	{

	}

    bool Initialize(int64_t n_in, int64_t n_out, int64_t h_start, int64_t h_lstm, int64_t lstm_layers, double std)
    {
	    this->n_in = n_in;
	    this->n_out = n_out;
	    this->h_lstm = h_lstm;
	    lstm = torch::nn::LSTM(torch::nn::LSTMOptions(n_in, h_lstm).num_layers(lstm_layers).batch_first(true));
	    actor_network = torch::nn::Sequential(
		    torch::nn::Linear(h_lstm, h_start),
		    torch::nn::ReLU(),
		    torch::nn::Linear(h_start, h_start/2),
			torch::nn::ReLU(),
		    torch::nn::Linear(h_start / 2, h_start/4),
		    torch::nn::ReLU(),
		    torch::nn::Linear(h_start / 4, h_start/8),
		    torch::nn::ReLU(),
		    torch::nn::Linear(h_start / 8, h_start / 16),
		    torch::nn::ReLU(),
		    torch::nn::Linear(h_start / 16, n_out)
		    //torch::nn::Tanh()
		    );
		//mu_ = torch::full(n_out, 0.);
	    log_std_ = torch::full(2, std::log(std));
		critic_network = torch::nn::Sequential(
		    torch::nn::Linear(h_lstm, h_start),
		    torch::nn::ReLU(),
		    torch::nn::Linear(h_start, h_start / 2),
		    torch::nn::ReLU(),
		    torch::nn::Linear(h_start / 2, h_start / 4),
		    torch::nn::ReLU(),
		    torch::nn::Linear(h_start / 4, h_start / 8),
		    torch::nn::ReLU(),
		    torch::nn::Linear(h_start / 8, h_start / 16),
		    torch::nn::ReLU(),
		    torch::nn::Linear(h_start / 16, 1)
		);

	    //printf("Created from 0\n");

		register_module("lstm", lstm);
	    register_module("actor_network", actor_network);
        register_parameter("log_std", log_std_, true);
	    register_module("critic_network", critic_network);

		this->lstm->flatten_parameters();
	
		//std::cout << log_std_ << std::endl;
	    return true;
    }

	bool BFloat16Heads = false;

	// Leave LSTM state and PPO arithmetic in FP32. Keep FP32 master weights;
	// casts in the linear layers remain differentiable during training.
	torch::Tensor ForwardHead(torch::nn::Sequential &head, torch::Tensor input)
	{
		if(!BFloat16Heads)
			return head->forward(input);
		input = input.to(torch::kBFloat16);
		for(const auto &module : head->children())
		{
			if(auto *linear = module->as<torch::nn::Linear>())
				input = at::linear(input, linear->weight.to(torch::kBFloat16), linear->bias.to(torch::kBFloat16));
			else
				input = input.relu(); // Both heads alternate Linear and ReLU.
		}
		return input.to(torch::kFloat32);
	}

	// The same ball-relative mean must be used for sampling and recurrent replay.
	torch::Tensor Policy(torch::Tensor feature, torch::Tensor observation)
	{
		return AddBearing(ForwardHead(actor_network, feature), observation);
	}

	static torch::Tensor AddBearing(const torch::Tensor &raw, const torch::Tensor &observation)
	{
		auto bearing = observation.reshape({-1, observation.size(-1)}).slice(1, 40, 42);
		return torch::cat({raw.slice(1, 0, 2) + 0.85 * bearing, raw.slice(1, 2)}, 1);
	}

    // Forward pass.
    auto actor_forward(torch::Tensor x) -> torch::Tensor
    {
        // Actor.
	    torch::Tensor action;
	    try
	    {
		    // Expect x shape [batch, n_in]. Convert to sequence length 1 for LSTM.
		    auto seq = x.unsqueeze(1); // [batch, 1, n_in]
		    auto lstm_out_tuple = lstm->forward(seq);
		    auto lstm_out = std::get<0>(lstm_out_tuple); // [batch, 1, lstm_hidden]
		    auto feat = lstm_out.squeeze(1); // [batch, lstm_hidden]
		    action = Policy(feat, x);
	    }
	    catch(const std::exception &e)
	    {
		    std::cout << "actor_network->forward crashed with reason: " << e.what() << std::endl;
		    system("PAUSE");
	    }

	    return action;
    }

	// Forward pass for a sequence with provided LSTM hidden state.
    // Input `x` shape: [batch, n_in]
    // `h`/`c` shape: [num_layers, batch, lstm_hidden]
    // Returns tuple: (actions_seq [batch, n_out], h_out, c_out)
    auto actor_forward(torch::Tensor x, torch::Tensor h, torch::Tensor c) -> std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
    {
	    // Run LSTM with provided hidden state
	    auto seq = x.unsqueeze(1);
	    auto lstm_out_tuple = lstm->forward(seq, std::make_tuple(h, c));
	    auto lstm_out = std::get<0>(lstm_out_tuple); // [batch, seq_len, lstm_hidden]
	    auto h_out_tuple = std::get<1>(lstm_out_tuple);
	    auto h_out = std::get<0>(h_out_tuple);
	    auto c_out = std::get<1>(h_out_tuple);
	    // std::cout << "lstm_out sizes: " << lstm_out.sizes() << std::endl;
	    //  Flatten time dimension to apply actor network to each timestep
	    auto batch = lstm_out.size(0);
	    auto seq_len = lstm_out.size(1);
	    auto feat = lstm_out.reshape({batch * seq_len, this->h_lstm});
	    auto actions_flat = Policy(feat, seq);
	    //auto actions = actions_flat.reshape({batch, seq_len, n_out});
	    // std::cout << "actions sizes: " << lstm_out.sizes() << std::endl;
	    return {actions_flat, h_out, c_out};
    }

	// Forward pass for a sequence with provided LSTM hidden state.
    // Input `seq` shape: [batch, seq_len, n_in]
    // `h`/`c` shape: [batch, num_layers, lstm_hidden]
    // Returns tuple: (actions_seq [batch, seq_len, n_out], h_out, c_out)
    auto actor_forward_sequence(torch::Tensor seq, torch::Tensor h, torch::Tensor c) -> std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
    {
	    // Run LSTM with provided hidden state
	    auto lstm_out_tuple = lstm->forward(seq, std::make_tuple(h, c));
	    auto lstm_out = std::get<0>(lstm_out_tuple); // [batch, seq_len, lstm_hidden]
	    auto h_out_tuple = std::get<1>(lstm_out_tuple);
	    auto h_out = std::get<0>(h_out_tuple);
	    auto c_out = std::get<1>(h_out_tuple);
	    //std::cout << "lstm_out sizes: " << lstm_out.sizes() << std::endl;
	    // Flatten time dimension to apply actor network to each timestep
	    auto batch = lstm_out.size(0);
	    auto seq_len = lstm_out.size(1);
	    auto feat = lstm_out.reshape({batch * seq_len, this->h_lstm});
	    auto actions_flat = Policy(feat, seq);
	    auto actions = actions_flat.reshape({batch, seq_len, n_out});
	    //std::cout << "actions sizes: " << lstm_out.sizes() << std::endl;
	    return {actions, h_out, c_out};
    }

    // Forward pass.
    auto critic_forward(torch::Tensor x) -> torch::Tensor
    {
	    // Critic.
	    // Pass through LSTM first the same way as actor
	    auto seq = x.unsqueeze(1);
	    auto lstm_out_tuple = lstm->forward(seq);
	    auto lstm_out = std::get<0>(lstm_out_tuple);
	    auto feat = lstm_out.squeeze(1);
	    torch::Tensor val = ForwardHead(critic_network, feat);
	    return val;
    }

	// Critic forward for sequence with provided LSTM hidden state.
    // Input `x` shape: [batch, n_in]
    // Returns tuple: (values_seq [batch, 1], h_out, c_out)
    auto critic_forward(torch::Tensor x, torch::Tensor h, torch::Tensor c) -> std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
    {
		auto seq = x.unsqueeze(1);
	    auto lstm_out_tuple = lstm->forward(seq, std::make_tuple(h, c));
	    auto lstm_out = std::get<0>(lstm_out_tuple); // [batch, seq_len, lstm_hidden]
	    auto h_out_tuple = std::get<1>(lstm_out_tuple);
	    auto h_out = std::get<0>(h_out_tuple);
	    auto c_out = std::get<1>(h_out_tuple);

	    auto batch = lstm_out.size(0);
	    auto seq_len = lstm_out.size(1);
	    auto feat = lstm_out.reshape({batch * seq_len, this->h_lstm});
	    auto vals_flat = ForwardHead(critic_network, feat);
	    return {vals_flat, h_out, c_out};
    }

	// Critic forward for sequence with provided LSTM hidden state.
    // Input `seq` shape: [batch, seq_len, n_in]
    // Returns tuple: (values_seq [batch, seq_len, 1], h_out, c_out)
    auto critic_forward_sequence(torch::Tensor seq, torch::Tensor h, torch::Tensor c) -> std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
    {
	    auto lstm_out_tuple = lstm->forward(seq, std::make_tuple(h, c));
	    auto lstm_out = std::get<0>(lstm_out_tuple); // [batch, seq_len, lstm_hidden]
	    auto h_out_tuple = std::get<1>(lstm_out_tuple);
	    auto h_out = std::get<0>(h_out_tuple);
	    auto c_out = std::get<1>(h_out_tuple);

	    auto batch = lstm_out.size(0);
	    auto seq_len = lstm_out.size(1);
	    auto feat = lstm_out.reshape({batch * seq_len, this->h_lstm});
	    auto vals_flat = ForwardHead(critic_network, feat);
	    auto vals = vals_flat.reshape({batch, seq_len, 1});
	    return {vals, h_out, c_out};
    }

	// Copy constructor
    ActorCriticImpl(const ActorCriticImpl *other)
    {
	    // Clone the actor network from the other model
	    actor_network = std::dynamic_pointer_cast<torch::nn::SequentialImpl>(other->actor_network->clone());

	    // Clone the critic network from the other model
	    critic_network = std::dynamic_pointer_cast<torch::nn::SequentialImpl>(other->critic_network->clone());

		// Clone the critic network from the other model
	    lstm = std::dynamic_pointer_cast<torch::nn::LSTMImpl>(other->lstm->clone());
	    this->lstm->flatten_parameters();
	    // Copy the log_std_ parameter
	    log_std_ = other->log_std_.detach().clone();
	    if(!other->is_training())
	    {
		    this->eval();
	    }
	    else
	    {
		    this->train();
	    }
	    //printf("Copied\n");
	    register_module("lstm", lstm);
	    register_module("actor_network", actor_network);
	    register_parameter("log_std", log_std_, false);
	    register_module("critic_network", critic_network);
    }

	void copy_from(const ActorCriticImpl *other)
    {
		//printf("1\n");
	    // Clone the actor network from the other model
		actor_network = std::dynamic_pointer_cast<torch::nn::SequentialImpl>(other->actor_network->clone());
	    //actor_network = *(torch::nn::Sequential*)(other->actor_network->clone().get());
		//printf("1\n");

	    // Clone the critic network from the other model
		critic_network = std::dynamic_pointer_cast<torch::nn::SequentialImpl>(other->critic_network->clone());
		//printf("1\n");
		//std::cout << other->log_std_ << std::endl;
		//  Clone the critic network from the other model
		lstm = std::dynamic_pointer_cast<torch::nn::LSTMImpl>(other->lstm->clone());
		this->lstm->flatten_parameters();
	    // Copy the log_std_ parameter
	    log_std_ = other->log_std_.detach().clone();
	    if(!other->is_training())
	    {
		    this->eval();
	    }
	    else
	    {
		    this->train();
	    }
	    //std::cout << log_std_ << std::endl;
    }

	// Forward pass.
    auto actor_parameters()
    {
	    return actor_network->parameters();
    }

	// Forward pass.
    auto critic_parameters()
    {
	    return critic_network->parameters();
    }

	// Fast normal without synchronization that torch::normal do
	torch::Tensor fast_normal(torch::Tensor mean, torch::Tensor log_std)
    {
	    // Ensure tensors are on CUDA
	    TORCH_CHECK(mean.is_cuda() && log_std.is_cuda(), "Tensors must be on CUDA");

	    // Generate two uniform random tensors (0,1)
	    // rand_like outputs in range [0,1), so rotate it to avoid log(0) which is inf
	    auto U1 = 1 - torch::rand_like(mean, torch::kCUDA);
	    auto U2 = torch::rand_like(mean, torch::kCUDA);

	    // Box-Muller transform
	    auto R = torch::sqrt(-2.0 * torch::log(U1));
	    auto theta = 2.0 * M_PI * U2;

	    // Two independent normal samples
	    auto Z = R * torch::cos(theta);

		auto std = torch::exp(log_std);

	    // Scale by std and shift by mean
		return Z * std + mean;
    }

	// Forward pass.
    auto normal_angles(torch::Tensor x) -> torch::Tensor
    {
	    if(this->is_training())
	    {
		    torch::Tensor action = x.clone();
		    try
		    {
			    //action = at::normal(x, log_std_.exp().expand_as(x));
			    action.slice(1, 0, 2) = fast_normal(action.slice(1, 0, 2), log_std_);
		    }
		    catch(const std::exception &e)
		    {
			    std::cout << "KEK: " << e.what() << std::endl;
			    //std::cout << "Sizes of log_std_:" << log_std_ << std::endl;
			    /*std::cout << std << std::endl;
			    std::cout << std.device() << std::endl;
			    std::cout << std.dtype() << std::endl;
			    std::cout << std.sizes() << std::endl;*/
			    system("PAUSE");
		    }
		    return action;
	    }
	    else
	    {
		    return x;
	    }
    }

    // Initialize network.
    void normal(double mu, double std) 
    {
        torch::NoGradGuard no_grad;

        for (auto& p: this->parameters()) 
        {
            p.normal_(mu,std);
        }         
    }

	// Gaussian entropy
    auto entropy_gaussian() -> torch::Tensor
    {
	    // Differential entropy of normal distribution. For reference https://pytorch.org/docs/stable/_modules/torch/distributions/normal.html#Normal
	    auto gaussian_entropy = 0.5 + 0.5 * log(2 * M_PI) + log_std_;
	    //std::cout << gaussian_entropy.sizes() << std::endl;
	    // Sum over the last dimension (angle components)
	    return gaussian_entropy.sum(); // Shape [...]
    }

	// Bernoulli entropy
    auto entropy_bernoulli(torch::Tensor probs) -> torch::Tensor
    {
	    probs = probs.clamp(EPSILON, 1.f - EPSILON);
	    auto log_probs = torch::log(probs);
	    auto log_1_minus_probs = torch::log(1.0 - probs);
	    return -(probs * log_probs + (1.0 - probs) * log_1_minus_probs);
    }

    // Categorical entropy
    auto entropy_categorical(torch::Tensor probs) -> torch::Tensor
    {
	    probs = probs.clamp(EPSILON);
		auto log_probs = torch::log(probs);
	    return -(probs * log_probs).sum(-1);
    }

    auto entropy(torch::Tensor action) -> torch::Tensor
    {
	    auto angle_entropy = entropy_gaussian();
        
		auto probs = torch::sigmoid(action.slice(1, 5, 6)); // Shape [batch_size, 1]
		auto hook_entropy = entropy_bernoulli(probs);
		probs = torch::sigmoid(action.slice(1, 6, 7)); // Shape [batch_size, 1]
		auto hammer_entropy = entropy_bernoulli(probs);

		probs = torch::softmax(action.slice(1, 2, 5), 1); // Shape [batch_size, 3]
		auto direction_entropy = entropy_categorical(probs);

		hook_entropy = hook_entropy.squeeze(-1); // Convert from [batch_size, 1] to [batch_size]
		hammer_entropy = hammer_entropy.squeeze(-1);

        return angle_entropy + hook_entropy + hammer_entropy + direction_entropy;
    }

	// Extract log probabilities for categorical distribution
    torch::Tensor log_prob_categorical_batch(torch::Tensor logits, torch::Tensor actions)
    {
	    // Clamp logits to prevent extreme values
	    logits = logits.clamp(-100.0, 100.0); // Prevent overflow in softmax
	    // Compute log probabilities for all actions
	    auto log_probs = torch::log_softmax(logits, -1);
	    actions = actions.to(torch::kInt64);

	    // Extract the log probability of the sampled actions
	    return log_probs.gather(-1, actions); // unsqueeze(-1) .squeeze(-1)
    }

	// Extract log probabilities for Bernoulli distribution
    torch::Tensor log_prob_bernoulli_batch(torch::Tensor logits, torch::Tensor actions)
    {
	    // Clamp logits to prevent extreme values
	    logits = logits.clamp(-100.0, 100.0); // Prevent overflow in softmax
	    // Compute probabilities
	    auto probs = torch::sigmoid(logits).clamp(EPSILON, 1.f - EPSILON);

	    // Compute log probabilities
	    return torch::where(
		    actions == 1,
		    torch::log(probs),
		    torch::log(1.0 - probs));
    }

    // Physics determines whether the sampled direction was consumed after inference.
    static torch::Tensor MaskedLogProb(const torch::Tensor &parts, const torch::Tensor &active)
    {
        return parts.narrow(1, 0, 1) + parts.narrow(1, 1, 1).masked_fill(~active, 0);
    }

    torch::Tensor LogProbParts(torch::Tensor logits, torch::Tensor sampled)
    {
		// Apply tanh to first 2 outputs
	    auto mu_ = torch::tanh(logits.slice(1, 0, 2));
	    auto _action = sampled.slice(1, 0, 2);

        // Logarithmic probability of taken action, given the current distribution.
	    torch::Tensor var = (log_std_ + log_std_).exp();
	    auto aimLogProb = -((_action - mu_) * (_action - mu_)) / (2 * var) - log_std_ - log(sqrt(2 * M_PI));
		auto direction = log_prob_categorical_batch(logits.slice(1, 2, 5), sampled.slice(1, 2, 3));
		auto hook = log_prob_bernoulli_batch(logits.slice(1, 5, 6), sampled.slice(1, 3, 4));
		auto hammer = log_prob_bernoulli_batch(logits.slice(1, 6, 7), sampled.slice(1, 4, 5));
		return torch::cat({direction + hook + hammer, aimLogProb.sum(1, true)}, 1);
    }
};

TORCH_MODULE(ActorCritic);

// Each historical bot has its own fixed policy and recurrent state. Pack the
// selected weights once per assignment so a layer takes one batched GPU call.
struct OpponentBatch
{
	struct Layer
	{
		torch::Tensor Weight, Bias;

		torch::Tensor Apply(const torch::Tensor &x) const
		{
			return torch::baddbmm(Bias, Weight, x.unsqueeze(2)).squeeze(2);
		}
	};

	Layer Input, Hidden;
	std::vector<Layer> Head;

	void Pack(const std::vector<ActorCritic> &bots, torch::Device target)
	{
		torch::NoGradGuard guard;
		std::vector<torch::Tensor> weights, biases;
		auto pack = [&]() {
			Layer layer{torch::stack(weights).to(target), torch::stack(biases).to(target).unsqueeze(2)};
			weights.clear();
			biases.clear();
			return layer;
		};
		for(const auto &bot : bots)
		{
			auto params = bot->lstm->named_parameters();
			weights.push_back(params["weight_ih_l0"]);
			biases.push_back(params["bias_ih_l0"]);
		}
		Input = pack();
		for(const auto &bot : bots)
		{
			auto params = bot->lstm->named_parameters();
			weights.push_back(params["weight_hh_l0"]);
			biases.push_back(params["bias_hh_l0"]);
		}
		Hidden = pack();
		Head.clear();
		for(size_t i = 0; i < bots.front()->actor_network->size(); i += 2)
		{
			for(const auto &bot : bots)
			{
				const auto &linear = bot->actor_network->at<torch::nn::LinearImpl>(i);
				weights.push_back(linear.weight);
				biases.push_back(linear.bias);
			}
			Head.push_back(pack());
		}
	}

	std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> Forward(
		const torch::Tensor &obs, const torch::Tensor &h, const torch::Tensor &c) const
	{
		// LibTorch single-layer LSTM gate order is input, forget, cell, output.
		auto gates = (Input.Apply(obs) + Hidden.Apply(h.squeeze(0))).chunk(4, 1);
		auto nextC = gates[1].sigmoid() * c.squeeze(0) + gates[0].sigmoid() * gates[2].tanh();
		auto nextH = gates[3].sigmoid() * nextC.tanh();
		auto x = nextH;
		for(size_t i = 0; i < Head.size(); ++i)
		{
			x = Head[i].Apply(x);
			if(i + 1 < Head.size())
				x = x.relu();
		}
		auto logits = ActorCriticImpl::AddBearing(x, obs);
		return {logits, nextH.unsqueeze(0), nextC.unsqueeze(0)};
	}
};
