#include "NeuralNetwork.h"

#include <iostream>
#include <base/logger.h>
#include <base/math.h>
#include <base/vmath.h>

#include <engine/server.h>
#include <engine/console.h>
#include <engine/engine.h>
#include <engine/server/server.h>
#include <engine/shared/config.h>
#include <engine/shared/datafile.h>
#include <engine/shared/json.h>
#include <engine/shared/linereader.h>
#include <engine/shared/memheap.h>
#include <engine/storage.h>
#include <engine/kernel.h>
#include <game/server/gamecontext.h>
#include <game/server/gamecontroller.h>
#include <engine/map.h>
#include "engine/server/server.h"
#include <game/server/gamemodes/DDRace.h>

#include <numeric>
//#include <iostream>
#include <filesystem>

#include "NNStats.h"

namespace fs = std::filesystem;

using namespace std;

CServer *m_pServer;
IStorage *m_pStorage;
IConsole *m_pConsole;
CGameContext *m_pGameContext;
CCollision *m_pCollision;
CGameControllerDDRace *m_pController;

std::ofstream stats_logger;

vec2 left_spawn_pos = {162.5 * 32.f, 100.5 * 32.f};
vec2 right_spawn_pos = {184.5 * 32.f, 100.5 * 32.f};
vec2 ball_spawn_pos = {173.5 * 32.f, 110.5 * 32.f};

vec2 volleyball_area_start = {160 * 32.f, 98 * 32.f};
vec2 volleyball_area_end = {187 * 32.f, 119 * 32.f};
vec2 volleyball_area_sizes = volleyball_area_end - volleyball_area_start;
vec2 volleyball_area_center = (volleyball_area_start + volleyball_area_end) / 2.f;
//vec2 volleyball_area_left_side = (volleyball_area_start + volleyball_area_end) / 2.f;
//vec2 volleyball_area_right_side = (volleyball_area_start + volleyball_area_end) / 2.f;

vec2 volleyball_final_area_right_top_corner = {67 * 32.f, 60 * 32.f};

int GetFirstEmptySlotId()
{
	for(int ClientID = 0; ClientID < MAX_CLIENTS; ClientID++)
	{
		if(m_pServer->m_aClients[ClientID].m_State == CServer::CClient::STATE_EMPTY)
			return ClientID;
	}

	return -1;
}

bool GetEnemyAndBallId(int ClientID, int Team, int& enemy_id, int& ball_id) {
	enemy_id = ball_id = -1;
	for(int i = 0; i < MAX_CLIENTS; ++i)
	{
		if(i == ClientID || m_pController->m_Teams.m_Core.Team(i) != Team)
			continue;
		auto *character = m_pGameContext->GetPlayerChar(i);
		if(!character)
			continue;
		if(character->Core()->m_DeepFrozen)
			ball_id = i;
		else
			enemy_id = i;
	}
	return enemy_id >= 0 && ball_id >= 0;
}

bool InTheVolleyballArea(vec2 position)
{
	return position.x >= volleyball_area_start.x && position.x <= volleyball_area_end.x &&
		   position.y >= volleyball_area_start.y && position.y <= volleyball_area_end.y;
}

//CPlayer *CNeuralNetwork::GetEmptyTeam(int ClientID)
//{
//	return m_pGameContext->m_apPlayers[ClientID];
//}

CPlayer *CNeuralNetwork::AddBot(std::string name, vec2 spawn_pos = {0,0})
{
	for(int ClientID = 0; ClientID < MAX_CLIENTS; ClientID++)
	{
		if(m_pServer->m_aClients[ClientID].m_State == CServer::CClient::STATE_EMPTY)
		{
			// m_aClients[ClientID].m_aName = "Bot";
			memcpy_s(m_pServer->m_aClients[ClientID].m_aName, 16, name.c_str(), name.length() + 1);

			m_pServer->m_aClients[ClientID].m_State = CServer::CClient::STATE_INGAME;
			m_pServer->m_aClients[ClientID].m_SnapRate = CServer::CClient::SNAPRATE_FULL;
			m_pServer->m_aClients[ClientID].m_DDNetVersion = VERSION_DDRACE;
			m_pServer->m_aClients[ClientID].m_pRconCmdToSend = 0;

			m_pGameContext->OnClientConnected(ClientID, nullptr);
			m_pGameContext->OnClientEnter(ClientID);

			CPlayer *pPlayer = m_pGameContext->m_apPlayers[ClientID];
			pPlayer->SetAfk(false);
			pPlayer->TryRespawn(spawn_pos);

			return pPlayer;
		}
	}

	return nullptr;
}

//CPlayer *CNeuralNetwork::DisconnectBot(int ClientID, vec2 spawn_pos = {0, 0})
//{
//	for(int ClientID = 0; ClientID < MAX_CLIENTS; ClientID++)
//	{
//		if(m_pServer->m_aClients[ClientID].m_State == CServer::CClient::STATE_EMPTY)
//		{
//			// m_aClients[ClientID].m_aName = "Bot";
//			memcpy(m_pServer->m_aClients[ClientID].m_aName, name, strlen(name) + 1);
//
//			m_pServer->m_aClients[ClientID].m_State = CServer::CClient::STATE_INGAME;
//			m_pServer->m_aClients[ClientID].m_SnapRate = CServer::CClient::SNAPRATE_FULL;
//			m_pServer->m_aClients[ClientID].m_DDNetVersion = VERSION_DDRACE;
//			m_pServer->m_aClients[ClientID].m_pRconCmdToSend = 0;
//
//			m_pGameContext->OnClientConnected(ClientID, nullptr);
//			m_pGameContext->OnClientEnter(ClientID);
//
//			CPlayer *pPlayer = m_pGameContext->m_apPlayers[ClientID];
//			pPlayer->SetAfk(false);
//			pPlayer->TryRespawn(spawn_pos);
//
//			return pPlayer;
//		}
//	}
//
//	return nullptr;
//}

// Number should be exact number like in game
bool CNeuralNetwork::IsSwitchEnabled(int Number, int Team)
{
	auto *switcher = &m_pGameContext->Switchers()[Number];
	return switcher->m_aStatus[Team];
}

// team starts from 1
// Number should be exact number like in game
void CNeuralNetwork::ChangeSwitchState(int Number, int Team, bool state)
{
	auto *switcher = &m_pGameContext->Switchers()[Number];

	switcher->m_aStatus[Team] = state;
	switcher->m_aEndTick[Team] = 0;
	switcher->m_aType[Team] = state ? TILE_SWITCHOPEN : TILE_SWITCHCLOSE;
	switcher->m_aLastUpdateTick[Team] = m_pServer->Tick();
}

/// team starts from 1
// Number should be exact number like in game
void CNeuralNetwork::RespawnTeam(int Team)
{
	int ball_id = (Team - 1) * 3 + 2;

	model_manager->ResetBotMemory((Team - 1) * 2);
	model_manager->ResetBotMemory((Team - 1) * 2 + 1);

	for(size_t i = 0; i < 3; i++)
	{
		auto bot_id = (Team - 1) * 3 + i;
		auto bot = vBots[bot_id];

		bot->KillCharacter();

		vLastCharacterState[bot_id] = {};

		vec2 spawn_pos;

		if(i % 3 == 2)
		{
			spawn_pos = ball_spawn_pos;
		}
		else
		{
			spawn_pos = i % 3 == 0 ? left_spawn_pos : right_spawn_pos;

			float rand_are_spawn = random_float();

			if(rand_are_spawn > 0.6f)
			{
				spawn_pos = volleyball_area_start;
				spawn_pos.y += 1.5f * 32.f;
				if(rand_are_spawn > 0.9)
					spawn_pos.x += i % 3 == 0 ? 15.5f * 32.f : 1.5f * 32.f;
				else
					spawn_pos.x += i % 3 == 0 ? 1.5f * 32.f : 15.5f * 32.f;

				spawn_pos.x += 10.f * 32.f * random_float();
				spawn_pos.y += 15.f * 32.f * random_float();
			}
		}
		bot->TryRespawn(spawn_pos);
		if(m_pController->m_Teams.SetCharacterTeam(bot->GetCID(), Team) != nullptr)
		{
			std::cout << "Fuck setting team" << std::endl;
		}
		bot->GetCharacter()->SetActiveWeapon(WEAPON_HAMMER);
		bot->GetCharacter()->m_TeleCheckpoint = i % 3 + 1;

		/*if (!model_manager->IsTraining())
		{
			char aFilename[IO_MAX_PATH_LENGTH];
			str_format(aFilename, sizeof(aFilename), "%s_%s_%d_%llu.demo", m_pServer->m_aCurrentMap, name.c_str(), m_pServer->m_NetServer.Address().port, time_get_impl());
			string path_demo = "train/" + dir_name + "/demos/" + aFilename;
			int ret = m_pServer->m_aDemoRecorder[i].Start(m_pStorage, m_pConsole, path_demo.c_str(), m_pGameContext->NetVersion(), m_pServer->m_aCurrentMap, &m_pServer->m_aCurrentMapSha256[CServer::MAP_TYPE_SIX], m_pServer->m_aCurrentMapCrc[CServer::MAP_TYPE_SIX], "server", m_pServer->m_aCurrentMapSize[CServer::MAP_TYPE_SIX], m_pServer->m_apCurrentMapData[CServer::MAP_TYPE_SIX]);
		}*/
		vBotRewards[bot_id] = 0;
	}
	m_pController->m_Teams.ResetRoundState(Team);
	// Start
	ChangeSwitchState(1, Team, true);
	ChangeSwitchState(2, Team, true);
	ChangeSwitchState(3, Team, true);

	// Ball falling for score mode
	ChangeSwitchState(13, Team, false);
	ChangeSwitchState(10, Team, true);
	ChangeSwitchState(11, Team, true);
	ChangeSwitchState(12, Team, true);
	ChangeSwitchState(14, Team, true);
	ChangeSwitchState(15, Team, true);
	ChangeSwitchState(16, Team, true);
	ChangeSwitchState(20, Team, false);
	ChangeSwitchState(17, Team, true);
	ChangeSwitchState(18, Team, true);
	ChangeSwitchState(19, Team, true);
	ChangeSwitchState(21, Team, true);
	ChangeSwitchState(22, Team, true);
	ChangeSwitchState(23, Team, true);
	ChangeSwitchState(24, Team, true);
	ChangeSwitchState(32, Team, true);

	vBots[ball_id]->GetCharacter()->SetDeepFrozen(true);
	vTeamTickCounter[Team - 1] = 0;
	m_Rallies[Team - 1] = {};
}

bool CNeuralNetwork::CanStartFight(int id) const
{
	if(is_training || m_pGameContext->Switchers().size() <= 32 || fights.size() >= count_player_bots)
		return false;
	for(const auto &fight : fights)
		if(fight.human == id)
			return false;
	int free_slots = 0;
	for(int i = 0; i < MAX_CLIENTS; ++i)
		if(m_pServer->m_aClients[i].m_State == CServer::CClient::STATE_EMPTY)
			++free_slots;
	return free_slots >= 2;
}

void CNeuralNetwork::RemoveBot(int id)
{
	m_pGameContext->OnClientDrop(id, "Volleyball match ended");
	m_pServer->m_aClients[id].Reset();
	m_pServer->m_aClients[id].m_State = CServer::CClient::STATE_EMPTY;
}

void CNeuralNetwork::EndFight(int id)
{
	for(size_t i = 0; i < fights.size(); ++i)
	{
		const auto fight = fights[i];
		if(fight.human != id && fight.opponent != id && fight.ball != id)
			continue;
		fights.erase(fights.begin() + i);
		vBots.erase(vBots.begin() + i);
		vInputInputs.resize(fights.size());
		vOutputs.clear();
		model_manager->ResetAllBotsMemory();
		if(id != fight.opponent)
			RemoveBot(fight.opponent);
		if(id != fight.ball)
			RemoveBot(fight.ball);
		return;
	}
}

void CNeuralNetwork::BeforeMapChange()
{
	while(!fights.empty())
		EndFight(fights.back().human);
}

void CNeuralNetwork::AfterMapChange()
{
	m_pController = (CGameControllerDDRace *)m_pGameContext->m_pController;
	m_pCollision = m_pGameContext->Collision();
}

void CNeuralNetwork::StartFight(CPlayer *player, bool right_side, int Team)
{
	auto *enemy_bot = AddBot("Bot" + to_string(GetFirstEmptySlotId()), right_side ? left_spawn_pos : right_spawn_pos);
	auto *ball_bot = AddBot("Ball" + to_string(GetFirstEmptySlotId()), ball_spawn_pos);
	if(!enemy_bot || !ball_bot)
	{
		if(enemy_bot)
			RemoveBot(enemy_bot->GetCID());
		if(ball_bot)
			RemoveBot(ball_bot->GetCID());
		return;
	}
	player->KillCharacter();
	player->TryRespawn(right_side ? right_spawn_pos : left_spawn_pos);
	m_pController->m_Teams.SetCharacterTeam(player->GetCID(), Team);
	player->GetCharacter()->m_TeleCheckpoint = right_side ? 2 : 1;
	player->GetCharacter()->Core()->m_Jumps = 0;
	m_pController->m_Teams.SetCharacterTeam(enemy_bot->GetCID(), Team);
	enemy_bot->GetCharacter()->SetActiveWeapon(WEAPON_HAMMER);
	enemy_bot->GetCharacter()->m_TeleCheckpoint = right_side ? 1 : 2;
	enemy_bot->GetCharacter()->Core()->m_Jumps = 0;
	m_pController->m_Teams.SetCharacterTeam(ball_bot->GetCID(), Team);
	ball_bot->GetCharacter()->m_TeleCheckpoint = 3;
	ball_bot->GetCharacter()->Core()->m_Jumps = 0;
	ball_bot->GetCharacter()->SetDeepFrozen(true);
	fights.push_back({player->GetCID(), enemy_bot->GetCID(), ball_bot->GetCID()});
	vBots.push_back(enemy_bot);
	vInputInputs.resize(vBots.size());
	vOutputs.clear();
	model_manager->ResetBotMemory((int)vBots.size() - 1);

	m_pController->m_Teams.ResetRoundState(Team);
	m_pController->m_Teams.SetTeamLock(Team, true);
	// Start
	ChangeSwitchState(1, Team, true);
	ChangeSwitchState(2, Team, true);
	ChangeSwitchState(3, Team, true);

	// Ball falling for score mode
	ChangeSwitchState(13, Team, false);
	ChangeSwitchState(10, Team, true);
	ChangeSwitchState(11, Team, true);
	ChangeSwitchState(12, Team, true);
	ChangeSwitchState(14, Team, true);
	ChangeSwitchState(15, Team, true);
	ChangeSwitchState(16, Team, true);
	ChangeSwitchState(20, Team, false);
	ChangeSwitchState(17, Team, true);
	ChangeSwitchState(18, Team, true);
	ChangeSwitchState(19, Team, true);
	ChangeSwitchState(21, Team, true);
	ChangeSwitchState(22, Team, true);
	ChangeSwitchState(23, Team, true);
	ChangeSwitchState(24, Team, true);
	ChangeSwitchState(32, Team, true);

	//printf("4\n");
}

bool CNeuralNetwork::IsTraining()
{
	return is_training;
}

void CNeuralNetwork::OnInit()
{
	m_pServer = (CServer*)Kernel()->RequestInterface<IServer>();
	m_pStorage = Kernel()->RequestInterface<IStorage>();
	m_pConsole = Kernel()->RequestInterface<IConsole>();
	m_pGameContext = (CGameContext *)Kernel()->RequestInterface<IGameServer>();
	m_pCollision = m_pGameContext->Collision();
	m_pController = (CGameControllerDDRace *)m_pGameContext->m_pController;

	unsigned int Seed = 3112; // 3112

	//secure_random_fill(&Seed, sizeof(Seed));

	srand(Seed);

	// Also define NEURAL_NETWORK_TRAINING in Visual Studio settings to speed up ticks and gain more control(disable auto spawn)
	// !!!!!! Change MAX_CLIENTS and NET_MAX_CLIENTS to 64 when you not training
	#ifdef NEURAL_NETWORK_TRAINING
	is_training = true;
	#else
	is_training = false;
	#endif // NEURAL_NETWORK_TRAINING

	skip_tick = 3;
	cache_model_gap = 20;
	count_teams = 42;
	count_bots = count_teams * 3;
	count_player_bots = count_teams * 2;
	available_ticks_to_store = 1024000 / 2; // /2
	count_ticks = available_ticks_to_store / count_player_bots;
	update_tick = count_ticks * skip_tick;
	ticks_collected = last_update_tick = 0;

	load_model = false;
	load_folder_path = "train\\1770440708738";
	load_main_model_name = "last";

	if(const char *resume = std::getenv("DDNET_NN_RESUME"))
	{
		load_folder_path = resume;
		load_model = load_folder_path != "fresh";
	}
	if(!load_model && !is_training)
	{
		dbg_msg("neuralnetwork", "Live play requires a saved volleyball model");
		exit(1);
	}
	load_previous = load_model && fs::is_directory(load_folder_path + "\\models\\previous");
	bool record_initial_demo = true;

	const CMapItemLayerTilemap *pTileMap = m_pGameContext->Layers()->GameLayer();
	const CTile *pTiles = static_cast<CTile *>(Kernel()->RequestInterface<IMap>()->GetData(pTileMap->m_Data));

	dir_name = to_string(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count());

	if(is_training && (count_bots > MAX_CLIENTS || m_pGameContext->Switchers().size() <= 32))
	{
		dbg_msg("neuralnetwork", "Volleyball training requires %d slots and switch 32", count_bots);
		exit(1);
	}
	if(is_training)
	{
		// printf("Creating train directory with folders...\n");
		dbg_msg("neuralnetwork", "Creating train directory with folders...");
		try
		{
			if(fs_makedir("train") != 0)
				throw exception("Can't make train directory");

			if(fs_makedir((string("train\\") + dir_name).c_str()) != 0)
				throw exception("Can't make dir for this learning directory");

			if(fs_makedir(string("train\\" + dir_name + "\\models").c_str()) != 0)
				throw exception("Can't make models directory");

			if(fs_makedir(string("train\\" + dir_name + "\\models\\previous").c_str()) != 0)
				throw exception("Can't make previous models directory");

			if(fs_makedir(string("train\\" + dir_name + "\\demos").c_str()) != 0)
				throw exception("Can't make demos directory");

			// Reward v2 has a different scale and columns. Keep previous runs intact.
			{
				dbg_msg("neuralnetwork", "Creating stats.csv file for statistics...");
				{
					stats_logger.open("train\\" + dir_name + "\\stats.csv");

					// Define the CSV header using a vector
					std::vector<std::string> header_columns = {
						"Count episodes",
						"Count episodes with old",
						"Cumulative ball hits",
						"First bot cumulative score",
						"Second bot cumulative score",
						"Current bot cumulative score",
						"Old bot cumulative score",
						"Average freeze time",
						"Average ball absolute velocity",
						"Average ball velocity(x)",
						"Average first bot reward",
						"Average second bot reward",
						"Highest reward per tick",
						"TPS",
						"Training loss",
						"Actor loss",
						"Critic loss",
						"Critic Mean Absolute Error",
						"Critic Correlation Coefficient",
						"Entropy",
						"Angle entropy",
						"Hook entropy",
						"Hammer entropy",
						"Direction entropy",
						"Entropy coefficient",
						"Actor grad norm",
						"Critic grad norm",
						"Actor weight norm",
						"Critic weight norm",
						"Actor activation mean",
						"Actor activation std",
						"Learning rate",
						"Time since start",
						"Time to decide",
						"Time to tick",
						"Time rest",
						"Time pre forward",
						"Time forward",
						"Time normal",
						"Time to cpu",
						"Time process last",
						"Minimal Entropy",
						"Minimal Angle entropy",
						"Minimal Hook entropy",
						"Minimal Hammer entropy",
						"Minimal Direction entropy",
						"Maximal Entropy",
						"Maximal Angle entropy",
						"Maximal Hook entropy",
						"Maximal Hammer entropy",
						"Maximal Direction entropy",
						"Count ticks with current",
						"Count ticks with old",
						"Time to update",
						"Mean Ratio",
						"Std Ratio",
						"Minimal Ratio",
						"Maximal Ratio",
						"Approximate KL Divergence",
						"Ball hook starts",
						"First contacts",
						"Over-net returns",
						"Credited goals",
					};

					// Write the CSV header
					for(size_t i = 0; i < header_columns.size(); ++i)
					{
						stats_logger << header_columns[i];
						if(i < header_columns.size() - 1)
						{
							stats_logger << ","; // Add a comma between columns
						}
					}
					stats_logger << endl;
				}

				dbg_msg("neuralnetwork", "stats.csv file created and initialized.");
			}
		}
		catch(const std::exception &e)
		{
			dbg_msg("neuralnetwork", e.what());
			system("PAUSE");
			exit(1);
		}

		dbg_msg("neuralnetwork", "Train directory with folders created: %s.", ("train\\" + dir_name).c_str());
	}

	dbg_msg("neuralnetwork", "Initializing neural model...");

	try
	{
		model_manager = new ModelManager(is_training, "train\\" + dir_name, available_ticks_to_store, count_player_bots, Seed);
		if(load_model)
		{
			dbg_msg("neuralnetwork", "Loading model...");
			bool loaded = model_manager->LoadModels(load_folder_path, load_main_model_name, load_previous);
			if(!loaded)
			{
				dbg_msg("neuralnetwork", "Failed to load model from %s", load_folder_path.c_str());
				system("PAUSE");
				exit(1);
			}
			dbg_msg("neuralnetwork", "Model is loaded: true");
		}
	}
	catch(const std::exception &e)
	{
		std::cout << "Error during ModelManager initialization: " << e.what() << std::endl;
		system("PAUSE");
		exit(1);
	}

	dbg_msg("neuralnetwork", "Model initialized.");

	// Recording demo to spectate how model performs
	string path_demo;
	{
		if(model_manager->IsTraining() && record_initial_demo)
		{
			char aFilename[IO_MAX_PATH_LENGTH];
			str_format(aFilename, sizeof(aFilename), "%s_%d_%llu.demo", m_pServer->m_aCurrentMap, m_pServer->m_NetServer.Address().port, time_get_impl());
			path_demo = "train/" + dir_name + "/demos/" + aFilename;
			int ret = m_pServer->m_aDemoRecorder[MAX_CLIENTS].Start(m_pStorage, m_pConsole, path_demo.c_str(), m_pGameContext->NetVersion(), m_pServer->m_aCurrentMap, &m_pServer->m_aCurrentMapSha256[CServer::MAP_TYPE_SIX], m_pServer->m_aCurrentMapCrc[CServer::MAP_TYPE_SIX], "server", m_pServer->m_aCurrentMapSize[CServer::MAP_TYPE_SIX], m_pServer->m_apCurrentMapData[CServer::MAP_TYPE_SIX]);
		}
	}

	if(is_training)
	{
		dbg_msg("neuralnetwork", "Adding bots...");
		if(count_teams)
		{
			// vBotLastPos.resize(count_player_bots);
			// vBotLastVel.resize(count_player_bots);
			vBotRewards.assign(count_bots, 0);
			m_Rallies.resize(count_teams);
			vLastCharacterState.resize(count_bots);
			vInputInputs.resize(count_player_bots);
			// vInputBlocks.resize(count_bots);
			vOutputs.resize(count_player_bots);
			vTeamTickCounter.assign(count_teams, 0);
			// vIsPreviouslyHooked.resize(count_bots);
			// vPrevHookPos.resize(count_bots);
			// vBotsSpawnPos.resize(count_bots);
			// vBotsValidateSpawnPoint.resize(count_bots);
			// vBotsLastCheckPoint.resize(count_bots);
			// vBotsCumulativeRewards.resize(count_player_bots);
			// vBotBestDistance.resize(count_player_bots);

			for(size_t i = 0; i < count_bots; i++)
			{
				std::string name;

				if(i % 3 == 2)
					name = "Ball";
				else
					name = "Bot";

				name += to_string(i);

				auto bot = AddBot(name.c_str(), vec2(32.f, 32.f));
				if(!bot)
				{
					dbg_msg("neuralnetwork", "No slot for volleyball bot %d", (int)i);
					exit(1);
				}
				vBots.push_back(bot);
			}

			for(size_t i = 0; i < count_teams; i++)
			{
				RespawnTeam(i + 1);

				/*if (!model_manager->IsTraining())
				{
					char aFilename[IO_MAX_PATH_LENGTH];
					str_format(aFilename, sizeof(aFilename), "%s_%s_%d_%llu.demo", m_pServer->m_aCurrentMap, name.c_str(), m_pServer->m_NetServer.Address().port, time_get_impl());
					string path_demo = "train/" + dir_name + "/demos/" + aFilename;
					int ret = m_pServer->m_aDemoRecorder[i].Start(m_pStorage, m_pConsole, path_demo.c_str(), m_pGameContext->NetVersion(), m_pServer->m_aCurrentMap, &m_pServer->m_aCurrentMapSha256[CServer::MAP_TYPE_SIX], m_pServer->m_aCurrentMapCrc[CServer::MAP_TYPE_SIX], "server", m_pServer->m_aCurrentMapSize[CServer::MAP_TYPE_SIX], m_pServer->m_apCurrentMapData[CServer::MAP_TYPE_SIX]);
				}*/
			}
		}

		dbg_msg("neuralnetwork", "Bots added");
	}

	ticks_timer = time_get_impl();
	start_ticks = m_pServer->Tick();
	ticks_per_second = 0;

	decide_time = std::chrono::high_resolution_clock::now();
	cumulative_time_to_update = 0;
	cumulative_time_to_decide = 0;
	cumulative_time_to_tick = 0;
	cumulative_time_rest = 0;

	// Decide times
	cumulative_time_pre_forward = 0;
	cumulative_time_forward = 0;
	cumulative_time_normal = 0;
	cumulative_time_to_cpu = 0;
	cumulative_time_process_last = 0;

	respawn_all = false;
}

void CNeuralNetwork::PreTick()
{
	//printf("PreTick\n");
	//auto *switcher = &m_pGameContext->Switchers()[4];
	//// for(auto &Switcher : m_pGameContext->Switchers())
	//for(size_t team_id = 1; team_id <= count_teams; team_id++)
	//{
	//	switcher->m_aStatus[team_id] = true;
	//	switcher->m_aEndTick[team_id] = 0;
	//	switcher->m_aType[team_id] = TILE_SWITCHOPEN;
	//	switcher->m_aLastUpdateTick[team_id] = m_pServer->Tick();
	//}
	//std::cout << (!vBots[1]->GetCharacter()->Switchers().empty() && vBots[1]->GetCharacter()->Team() != TEAM_SUPER && vBots[1]->GetCharacter()->Switchers()[4].m_aStatus[vBots[1]->GetCharacter()->Team()]) << std::endl;
	if((time_get_impl() - ticks_timer) / time_freq() >= 1.0f)
	{
		ticks_per_second = m_pServer->Tick() - start_ticks;
		start_ticks = m_pServer->Tick();
		ticks_timer = time_get_impl();
	}
	auto now = std::chrono::high_resolution_clock::now();
	cumulative_time_rest += std::chrono::duration_cast<std::chrono::duration<float>>(now - decide_time).count() * 1000.f;
	decide_time = now;
	// Handle bots
	if(!IsTraining())
	{
		for(size_t i = fights.size(); i > 0; --i)
		{
			const auto fight = fights[i - 1];
			if(m_pController->m_Teams.m_Core.Team(fight.human) != m_pController->m_Teams.m_Core.Team(fight.opponent))
				EndFight(fight.human);
		}
	}
	if(m_pServer->Tick() % skip_tick == 0 && vBots.size())
	{
		//printf("1111\n");
		gamelayer = m_pGameContext->Layers()->GameLayer();
		pTiles = static_cast<CTile *>(Kernel()->RequestInterface<IMap>()->GetData(gamelayer->m_Data));
		int map_width = gamelayer->m_Width;
		int map_height = gamelayer->m_Height;
		if(respawn_all && IsTraining())
		{
			for(size_t i = 0; i < count_teams; i++)
			{
				RespawnTeam(i + 1);
			}
			respawn_all = false;
		}

		//  apply new input
		// decide_time = time_get_impl();
		int input_counter = 0;
		for(size_t i = 0; i < vBots.size(); i++)
		{
			auto bot = vBots[i];

			auto bot_character = bot->GetCharacter();
			CCharacterCore *bot_character_core;
			// auto bot_2_character = gamecontext->GetPlayerChar(bot_2->GetCID());

			if(!bot_character)
			{
				if(!IsTraining())
					++input_counter;
				continue;
			}

			int Team = bot_character->Team();

			// It is ball, because he is deep frozen
			if(bot_character->Core()->m_DeepFrozen)
			{
				continue;
			}

			bot_character_core = bot_character->Core();

			// Save character state
			if(IsTraining())
				vLastCharacterState[i].m_FreezeTime = bot_character->m_FreezeTime;

			int enemy_id = i % 3 == 0 ? i + 1 : i - 1;
			int ball_id = i % 3 == 0 ? i + 2 : i + 1;

			if(!IsTraining() && !GetEnemyAndBallId(bot->GetCID(), Team, enemy_id, ball_id))
			{
				input_counter += 1;
				continue;
			}

			//std::cout << "Enemy id: " << enemy_id << std::endl;
			//std::cout << "Ball id: " << ball_id << std::endl;

			int rotate = bot_character->m_TeleCheckpoint == 1 ? 1 : -1;

			auto enemy_character = m_pGameContext->GetPlayerChar(enemy_id);

			CCharacterCore *enemy_character_core = enemy_character->Core();

			CCharacterCore *ball_character_core = m_pGameContext->GetPlayerChar(ball_id)->Core();

			vec2 bot_pos = bot_character_core->m_Pos;
			vec2 enemy_pos = enemy_character_core->m_Pos;
			vec2 ball_pos = ball_character_core->m_Pos;

			ModelInputInputs *input_inputs = &vInputInputs[input_counter];

			input_inputs->side = -rotate;

			// Local bot
			//printf("12312\n");
			input_inputs->bot_pos = (bot_pos - volleyball_area_center) / (volleyball_area_sizes / 2.f);
			input_inputs->bot_pos.x *= rotate;
			if(input_inputs->bot_pos.x < -1.f || input_inputs->bot_pos.x > 1.f
				|| input_inputs->bot_pos.y < -1.f || input_inputs->bot_pos.y > 1.f)
			{
				input_inputs->bot_pos = {0, 0};
				input_inputs->bot_is_out_of_area = true;
				input_inputs->bot_freeze_time = 1.f;
				input_inputs->bot_hammer_time = 1.f;
			}
			else
			{
				input_inputs->bot_is_out_of_area = false;
				input_inputs->bot_freeze_time = std::clamp(bot_character->m_FreezeTime / (3.f * (float)SERVER_TICK_SPEED), 0.f, 1.f);
				input_inputs->bot_hammer_time = (float)bot_character->m_ReloadTimer / 16.f;
			}
			input_inputs->bot_vel = bot_character_core->m_Vel / 40.f;
			input_inputs->bot_vel.x *= rotate;

			input_inputs->bot_is_hooking = bot_character_core->m_HookState == HOOK_FLYING || bot_character_core->m_HookState == HOOK_GRABBED;
			input_inputs->bot_is_grabbed = bot_character_core->m_HookState == HOOK_GRABBED;
			input_inputs->bot_is_retracted = bot_character_core->m_HookState == HOOK_RETRACTED || (bot_character_core->m_HookState >= HOOK_RETRACT_START && bot_character_core->m_HookState <= HOOK_RETRACT_END);
			input_inputs->bot_hook_time = 1.f - bot_character_core->m_HookTick / ((float)SERVER_TICK_SPEED * 1.25f);

			if(!input_inputs->bot_is_out_of_area && input_inputs->bot_is_hooking)
			{
				auto hook_relative = (bot_character_core->m_HookPos - bot_character_core->m_Pos) / m_pGameContext->Tuning()->m_HookLength;

				input_inputs->bot_hook_pos = (bot_character_core->m_HookPos - volleyball_area_center) / (volleyball_area_sizes / 2.f);
				input_inputs->bot_hook_pos.x *= rotate;
				input_inputs->bot_hook_dir = bot_character_core->m_HookDir;
				input_inputs->bot_hook_dir.x *= rotate;

				auto ataned = atan2(hook_relative.y, hook_relative.x);
				auto angle_x = cos(ataned);
				auto angle_y = sin(ataned);
				input_inputs->bot_hook_angle = vec2(angle_x, angle_y);
				input_inputs->bot_hook_angle.x *= rotate;
			}
			else
			{
				input_inputs->bot_hook_pos = input_inputs->bot_hook_dir = input_inputs->bot_hook_angle = vec2(0, 0);
			}

			// Enemy

			input_inputs->enemy_pos = (enemy_pos - volleyball_area_center) / (volleyball_area_sizes / 2.f);
			input_inputs->enemy_pos.x *= rotate;
			if(input_inputs->enemy_pos.x < -1.f || input_inputs->enemy_pos.x > 1.f || input_inputs->enemy_pos.y < -1.f || input_inputs->enemy_pos.y > 1.f)
			{
				input_inputs->enemy_pos = {0, 0};
				input_inputs->enemy_is_out_of_area = true;
				input_inputs->enemy_freeze_time = 1.f;
				input_inputs->enemy_hammer_time = 1.f;
			}
			else
			{
				input_inputs->enemy_is_out_of_area = false;
				input_inputs->enemy_freeze_time = std::clamp(enemy_character->m_FreezeTime / (3.f * (float)SERVER_TICK_SPEED), 0.f, 1.f);
				input_inputs->enemy_hammer_time = (float)enemy_character->m_ReloadTimer / 16.f;
			}
			input_inputs->enemy_vel = enemy_character_core->m_Vel / 40.f;
			input_inputs->enemy_vel.x *= rotate;

			input_inputs->enemy_is_hooking = enemy_character_core->m_HookState == HOOK_FLYING || enemy_character_core->m_HookState == HOOK_GRABBED;
			input_inputs->enemy_is_grabbed = enemy_character_core->m_HookState == HOOK_GRABBED;
			input_inputs->enemy_is_retracted = enemy_character_core->m_HookState == HOOK_RETRACTED || (enemy_character_core->m_HookState >= HOOK_RETRACT_START && enemy_character_core->m_HookState <= HOOK_RETRACT_END);
			input_inputs->enemy_hook_time = 1.f - enemy_character_core->m_HookTick / ((float)SERVER_TICK_SPEED * 1.25f);

			if(!input_inputs->enemy_is_out_of_area && input_inputs->enemy_is_hooking)
			{
				auto hook_relative = (enemy_character_core->m_HookPos - enemy_character_core->m_Pos) / m_pGameContext->Tuning()->m_HookLength;

				input_inputs->enemy_hook_pos = (enemy_character_core->m_HookPos - volleyball_area_center) / (volleyball_area_sizes / 2.f);
				input_inputs->enemy_hook_pos.x *= rotate;
				input_inputs->enemy_hook_dir = enemy_character_core->m_HookDir;
				input_inputs->enemy_hook_dir.x *= rotate;

				auto ataned = atan2(hook_relative.y, hook_relative.x);
				auto angle_x = cos(ataned);
				auto angle_y = sin(ataned);
				input_inputs->enemy_hook_angle = vec2(angle_x, angle_y);
				input_inputs->enemy_hook_angle.x *= rotate;
			}
			else
			{
				input_inputs->enemy_hook_pos = input_inputs->enemy_hook_dir = input_inputs->enemy_hook_angle = vec2(0, 0);
			}

			//
			// Ball
			//

			input_inputs->ball_pos = (ball_pos - volleyball_area_center) / (volleyball_area_sizes / 2.f);
			input_inputs->ball_pos.x *= rotate;
			
			if(input_inputs->ball_pos.x < -1.f || input_inputs->ball_pos.x > 1.f || input_inputs->ball_pos.y < -1.f || input_inputs->ball_pos.y > 1.f)
			{
				input_inputs->ball_pos = {0, 0};
				input_inputs->ball_is_out_of_area = true;
			}
			else
				input_inputs->ball_is_out_of_area = false;

			input_inputs->ball_vel = ball_character_core->m_Vel / 40.f;
			input_inputs->ball_vel.x *= rotate;
			//vBotLastPos[i - ((i + 1) / 3)] = bot_pos;
			//vBotLastVel[i - ((i + 1) / 3)] = length(bot_character_core->m_Vel);

			input_counter += 1;
		}
		// cout << "Time calcs: " << (float)summerr / (float)time_freq() << endl;

		auto now = std::chrono::high_resolution_clock::now();
		cumulative_time_rest += std::chrono::duration_cast<std::chrono::duration<float>>(now - decide_time).count() * 1000.f;
		// cout << "Time rest: " << std::chrono::duration_cast<std::chrono::duration<float>>(now - decide_time).count() << endl;
		double time_pre_forward = 0;
		double time_forward = 0;
		double time_normal = 0;
		double time_to_cpu = 0;
		double time_process_last = 0;
		decide_time = std::chrono::high_resolution_clock::now();
		//printf("pree\n");
		try
		{
			vOutputs = model_manager->Decide(vInputInputs, time_pre_forward, time_forward, time_normal, time_to_cpu, time_process_last);
		}
		catch(const std::exception &e)
		{
			std::cout << "Decide ended with an error: " << e.what() << std::endl;
			throw;
		}
		//printf("postee\n");

		now = std::chrono::high_resolution_clock::now();
		//auto dur = std::chrono::duration_cast<std::chrono::duration<float>>(now - decide_time).count() * 1000.f;
		//std::cout << dur << std::endl;
		/*if(dur > 30.f)
		{
			dbg_msg("neuralnetwork", "Time: %f", dur);
		}*/
		cumulative_time_to_decide += std::chrono::duration_cast<std::chrono::duration<float>>(now - decide_time).count() * 1000.f;
		cumulative_time_pre_forward += time_pre_forward;
		cumulative_time_forward += time_forward;
		cumulative_time_normal += time_normal;
		cumulative_time_to_cpu += time_to_cpu;
		cumulative_time_process_last += time_process_last;
		// cout << "Time to decide: " << std::chrono::duration_cast<std::chrono::duration<float>>(now - decide_time).count() << endl;
		decide_time = std::chrono::high_resolution_clock::now();
	}
	decide_time = std::chrono::high_resolution_clock::now();
	//printf("Donee\n");
}

void CNeuralNetwork::PreOnClientPredictedEarlyInput()
{
	//for(size_t i = 0; i < vBots.size(); i++)
	//{
	//	auto bot = vBots[i];

	//	bot->UpdatePlaytime();

	//	if(i % 3 == 2)
	//	{
	//		continue;
	//	}

	//	//  Move bot wherever you want
	//	// m_Direction:
	//	// 1 - Right
	//	// 0 - Stay
	//	// -1 - Left

	//	int angle = 0;

	//	int rotate = i % 3 == 0 ? 1 : -1;

	//	auto bot_character = bot->GetCharacter();
	//	int model_jump = 0;
	//	vec2 model_angle;
	//	int model_direction = 0;
	//	int model_hook = 0;
	//	int model_hammer = 0;

	//	if(bot_character != nullptr)
	//	{
	//		ModelOutput returned_model = vOutputs[i - ((i + 1) / 3)]; // {0.0f}; //
	//		model_angle = returned_model.angle * 299.f;
	//		model_angle.x *= rotate;
	//		model_direction = returned_model.direction * rotate;
	//		model_hook = returned_model.hook;
	//		model_hammer = returned_model.hammer;
	//	}

	//	CNetObj_PlayerInput pApplyInput;
	//	mem_zero(&pApplyInput, sizeof(pApplyInput));
	//	pApplyInput.m_TargetX = (int)round(model_angle.x);
	//	pApplyInput.m_TargetY = (int)round(model_angle.y);
	//	// pApplyInput.m_Jump = model_jump;
	//	pApplyInput.m_Direction = model_direction;
	//	pApplyInput.m_Hook = model_hook;
	//	pApplyInput.m_WantedWeapon = WEAPON_HAMMER;
	//	pApplyInput.m_Fire = model_hammer;

	//	m_pGameContext->OnClientPredictedEarlyInput(bot->GetCID(), &pApplyInput);
	//}
}

void CNeuralNetwork::PreOnClientPredictedInput()
{
	//printf("PreOnClientPredictedInput\n");
	for(size_t i = 0; i < vBots.size() && vOutputs.size(); i++)
	{
		auto bot = vBots[i];

		bot->UpdatePlaytime();

		if(!bot->GetCharacter() || bot->GetCharacter()->Core()->m_DeepFrozen || (IsTraining() && i % 3 == 2))
		{
			continue;
		}

		//  Move bot wherever you want
		// m_Direction:
		// 1 - Right
		// 0 - Stay
		// -1 - Left

		auto bot_character = bot->GetCharacter();

		int rotate = bot_character->m_TeleCheckpoint == 1 ? 1 : -1;

		int model_jump = 0;
		vec2 model_angle;
		int model_direction = 0;
		int model_hook = 0;
		int model_hammer = 0;

		if(bot_character != nullptr)
		{
			ModelOutput returned_model = vOutputs[IsTraining() ? (i / 3) * 2 + i % 3 : i]; // {0.0f}; //
			model_angle = returned_model.angle * 299.f;
			model_angle.x *= rotate;
			model_direction = returned_model.direction * rotate;
			model_hook = returned_model.hook;
			model_hammer = returned_model.hammer;
		}

		CNetObj_PlayerInput pApplyInput;
		mem_zero(&pApplyInput, sizeof(pApplyInput));
		pApplyInput.m_TargetX = (int)round(model_angle.x);
		pApplyInput.m_TargetY = (int)round(model_angle.y);
		//pApplyInput.m_Jump = model_jump;
		pApplyInput.m_Direction = model_direction;
		pApplyInput.m_Hook = model_hook;
		// DDNet counts button transitions modulo INPUT_STATE_MASK.
		int fire = m_pGameContext->GetLastPlayerInput(bot->GetCID()).m_Fire;
		if((fire & 1) != model_hammer)
			fire = (fire + 1) & INPUT_STATE_MASK;
		pApplyInput.m_Fire = fire;

		m_pGameContext->OnClientPredictedEarlyInput(bot->GetCID(), &pApplyInput);
	}
}

void CNeuralNetwork::PostTick(float time_to_tick)
{
	//printf("PostTick\n");
	static float count_episodes_with_old = 0;
	static float freeze_cumulative_time = 0;
	static float first_bot_cumulative_reward = 0;
	static float second_bot_cumulative_reward = 0;

	// Collect ticks with current/old models for statistics
	static float count_ticks_with_current = 0;
	static float count_ticks_with_old = 0;

	// Score goaled
	static float first_bot_cumulative_score = 0;
	static float second_bot_cumulative_score = 0;

	// Old vs Current
	static float current_bot_cumulative_score = 0;
	static float old_bot_cumulative_score = 0;

	static float cumulative_ball_speed_x = 0;
	static float cumulative_ball_abs_speed = 0;
	static float cumulative_ball_hits = 0;
	static float highest_reward_per_tick = 0;
	static int count_updated = 0;

	static Volleyball::Metrics engagement;
	static constexpr float divide_reward_by = 10.f;
	static int force_stop_tick = 2000; // Decisions per match

	static const int64_t training_start = time_get_impl();
	static int completed_matches = 0;
	static int ball_samples = 0;

	//static std::vector<float> rewards;
	static float best_average = -1.f;
	static float last_saved = 9999999999999.f;

	auto now = std::chrono::high_resolution_clock::now();
	cumulative_time_to_tick += time_to_tick * 1000.f;

	// size_t summerr = 0;
	auto measure_rest = std::chrono::high_resolution_clock::now();
	// Record contacts at physics frequency, before evaluating a goal on that tick.
	if(IsTraining())
	{
		for(int team = 0; team < count_teams; ++team)
		{
			int first = team * 3;
			auto *ball = vBots[first + 2]->GetCharacter();
			if(!ball || !vBots[first]->GetCharacter() || !vBots[first + 1]->GetCharacter())
			{
				vLastCharacterState[first + 2].m_Interrupted = true;
				continue;
			}
			bool hits[2], hooks[2];
			for(int side = 0; side < 2; ++side)
			{
				auto *tee = vBots[first + side]->GetCharacter();
				hits[side] = tee->m_HittedBall;
				hooks[side] = tee->GetCore().m_HookedPlayer == vBots[first + 2]->GetCID();
				tee->m_HittedBall = false;
			}
			const vec2 pos = ball->m_Pos;
			m_Rallies[team].Tick((pos.x - volleyball_area_center.x) / 32.f,
				pos.y < 110.f * 32.f, InTheVolleyballArea(pos), ball->m_TeleportNum,
				hits, hooks, engagement);
		}
	}
	if(m_pServer->Tick() % skip_tick == 0)
	{
		auto demo_recorder = &m_pServer->m_aDemoRecorder[MAX_CLIENTS];

		for(size_t team_id = 0; team_id < count_teams && IsTraining(); team_id++)
		{
			bool match_is_done = false;

			int first_bot_id = team_id * 3;
			int second_bot_id = team_id * 3 + 1;
			int ball_id = team_id * 3 + 2;

			bool first_is_old = model_manager->IsOldModel(team_id * 2);
			bool second_is_old = model_manager->IsOldModel(team_id * 2 + 1);
			bool team_with_old = first_is_old || second_is_old;

			auto first_bot_character = vBots[first_bot_id]->GetCharacter();
			auto second_bot_character = vBots[second_bot_id]->GetCharacter();
			auto ball_character = vBots[ball_id]->GetCharacter();

			if(vLastCharacterState[ball_id].m_Interrupted)
			{
				model_manager->Reward(0.f, false, true);
				model_manager->Reward(0.f, false, true);
				RespawnTeam(team_id + 1);
				continue;
			}
			auto &rally = m_Rallies[team_id];
			rally.CheckServe(static_cast<int>(ball_character->m_Pos.x / 32.f),
				static_cast<int>(ball_character->m_Pos.y / 32.f), length(ball_character->Core()->m_Vel));
			auto consume = [&](CCharacter *tee, int id) {
				const bool entered = tee->m_FreezeTime && !vLastCharacterState[id].m_FreezeTime && InTheVolleyballArea(tee->m_Pos);
				const bool fell = tee->m_TeleportNum == 1 || tee->m_TeleportNum == 2;
				tee->m_TeleportNum = 0;
				tee->m_HammerMissed = tee->m_HookMissed = false;
				return rally.Consume(id - first_bot_id, entered, fell);
			};
			const float first_bot_reward = consume(first_bot_character, first_bot_id);
			const float second_bot_reward = consume(second_bot_character, second_bot_id);
			if(rally.Goal)
			{
				const bool leftWins = rally.Goal == 2;
				(leftWins ? first_bot_cumulative_score : second_bot_cumulative_score) += 1;
				if(team_with_old)
				{
					const bool oldWins = leftWins ? first_is_old : second_is_old;
					(oldWins ? old_bot_cumulative_score : current_bot_cumulative_score) += 1;
				}
				rally = {};
				ball_character->m_TeleportNum = 0;
			}

			++vTeamTickCounter[team_id];
			if(IsSwitchEnabled(4, team_id + 1)
				|| vTeamTickCounter[team_id] >= force_stop_tick)
			{
				match_is_done = true;

				if (team_with_old)
				{
					count_episodes_with_old += 1;
					count_ticks_with_old += vTeamTickCounter[team_id];
				}
				else
				{
					count_ticks_with_current += vTeamTickCounter[team_id];
				}

				++completed_matches;
			}
			else
			{
				if(InTheVolleyballArea(ball_character->m_Pos))
				{
					++ball_samples;
					cumulative_ball_speed_x += ball_character->Core()->m_Vel.x;
					cumulative_ball_abs_speed += length(ball_character->Core()->m_Vel);
					freeze_cumulative_time += first_bot_character->m_FreezeTime ? 1 : 0;
					freeze_cumulative_time += second_bot_character->m_FreezeTime ? 1 : 0;
				}
			}

			if(first_bot_reward > highest_reward_per_tick)
				highest_reward_per_tick = first_bot_reward;
			if(second_bot_reward > highest_reward_per_tick)
				highest_reward_per_tick = second_bot_reward;

			vBotRewards[first_bot_id] += first_bot_reward;
			vBotRewards[second_bot_id] += second_bot_reward;

			if (demo_recorder->IsRecording())
			{
				//printf("1");
				std::string first_bot_name = "Bot" + to_string(first_bot_id) + " " + to_string(vBotRewards[first_bot_id]);
				//printf("2");

				std::string second_bot_name = "Bot" + to_string(second_bot_id) + " " + to_string(vBotRewards[second_bot_id]);
				//printf("3");
				
				//std::cout << first_bot_name << "    " << second_bot_name << std::endl;
				//printf("4");

				str_copy(m_pServer->m_aClients[vBots[first_bot_id]->GetCID()].m_aName, first_bot_name.c_str(), 16);
				//printf("5");

				str_copy(m_pServer->m_aClients[vBots[second_bot_id]->GetCID()].m_aName, second_bot_name.c_str(), 16);
				//printf("6\n");

			}

			first_bot_cumulative_reward += first_bot_reward;
			second_bot_cumulative_reward += second_bot_reward;
			model_manager->Reward(first_bot_reward / divide_reward_by, false, match_is_done);
			model_manager->Reward(second_bot_reward / divide_reward_by, false, match_is_done);
			if(match_is_done)
				RespawnTeam(team_id + 1);
		}
		bool is_full = false;

		model_manager->SaveReplays(is_full);

		auto now = std::chrono::high_resolution_clock::now();
		cumulative_time_rest += std::chrono::duration_cast<std::chrono::duration<float>>(now - measure_rest).count() * 1000.f;

		ticks_collected += 1;

		if(is_full && IsTraining())
		{
			//printf("Updating\n");
			// decide_time = time_get_impl();

			float avg_first_bot_reward = first_bot_cumulative_reward / (float)(count_teams);
			float avg_second_bot_reward = second_bot_cumulative_reward / (float)(count_teams);
			float avg_freeze_time = freeze_cumulative_time / ((float)(m_pServer->Tick() - last_update_tick) / (float)skip_tick) / (float)count_player_bots;
			float avg_ball_abs_vel = cumulative_ball_abs_speed / std::max(1, ball_samples);
			float avg_ball_vel_x = cumulative_ball_speed_x / std::max(1, ball_samples);

			if(demo_recorder->IsRecording() && IsTraining())
			{
				demo_recorder->Stop();
				char aNewFilename[IO_MAX_PATH_LENGTH];
				str_format(aNewFilename, sizeof(aNewFilename), "average_freeze_%.2f_%s_%llu.demo", avg_freeze_time, m_pServer->m_aCurrentMap, time_get_impl());
				string path_demo = "train/" + dir_name + "/demos/" + aNewFilename;
				m_pStorage->RenameFile(demo_recorder->GetCurrentFilename(), path_demo.c_str(), IStorage::TYPE_ABSOLUTE);
			}
		
			// int64_t update_time = time_get_impl();
			NNStats stats;
			bool updated = false;
			size_t count_episodes = model_manager->GetCountEpisodes();

			float avg_first_bot_score = first_bot_cumulative_score / std::max(1, completed_matches);
			float avg_second_bot_score = second_bot_cumulative_score / std::max(1, completed_matches);
			cumulative_ball_hits = static_cast<float>(engagement.HammerHits);
			float avg_ball_hits = cumulative_ball_hits / std::max(1, completed_matches);

			static size_t count_episodes_processed = 0;

			bool cache_model = count_updated % cache_model_gap == 0 && model_manager->IsTraining();
			// Rollout metrics describe the policy before this optimizer update.
			auto save_snapshot = [&](const std::string &name) {
				try
				{
					model_manager->Save("train\\" + dir_name + "\\models\\" + name);
					return true;
				}
				catch(const std::exception &error)
				{
					dbg_msg("neuralnetwork", "Snapshot failed: %s", error.what());
					return false;
				}
			};
			// Select for constructive play instead of repeated hammer hits.
			const float playScore = (engagement.CreditedGoals + 0.25f * engagement.Returns) /
				static_cast<float>(std::max(1, completed_matches));
			if(playScore > best_average && save_snapshot("best"))
				best_average = playScore;
			if(avg_freeze_time < last_saved * 0.9f && save_snapshot("early_stopping_" + to_string(avg_freeze_time)))
				last_saved = avg_freeze_time;

			auto start_time = std::chrono::high_resolution_clock::now();
			model_manager->Update(avg_ball_hits, cache_model, updated,
				stats);
			now = std::chrono::high_resolution_clock::now();
			cumulative_time_to_update += std::chrono::duration_cast<std::chrono::duration<float>>(now - start_time).count() * 1000.;
			count_episodes_processed += count_episodes;

			auto update_tick_delta = m_pServer->Tick() - last_update_tick;
			last_update_tick = m_pServer->Tick();
			// cout << "Time update: " << (float)(time_get_impl() - decide_time) / (float)time_freq() << endl;
			if(updated)
			{
				count_updated += 1;
				//rewards.clear();
				model_manager->Save("train\\" + dir_name + "\\models\\last");

				stats_logger << count_episodes
				       << "," << count_episodes_with_old
				       << "," << cumulative_ball_hits
				       << "," << first_bot_cumulative_score
				       << "," << second_bot_cumulative_score
				       << "," << current_bot_cumulative_score
				       << "," << old_bot_cumulative_score
				       << "," << avg_freeze_time
				       << "," << avg_ball_abs_vel
				       << "," << avg_ball_vel_x
				       << "," << avg_first_bot_reward
				       << "," << avg_second_bot_reward
				       << "," << highest_reward_per_tick
				       << "," << ticks_per_second
				       << "," << stats.avg_training_loss
				       << "," << stats.avg_actor_loss
				       << "," << stats.avg_critic_loss
				       << "," << stats.critic_mean_absolute_error
				       << "," << stats.critic_correlation_coefficient
				       << "," << stats.avg_entropy
				       << "," << stats.avg_angle_entropy
				       << "," << stats.avg_hook_entropy
				       << "," << stats.avg_hammer_entropy
				       << "," << stats.avg_direction_entropy
				       << "," << model_manager->GetEntropyCoefficient()
				       << "," << stats.avg_actor_grad_norm
				       << "," << stats.avg_critic_grad_norm
				       << "," << stats.avg_actor_weight_norm
				       << "," << stats.avg_critic_weight_norm
				       << "," << stats.avg_actor_activation_mean
				       << "," << stats.avg_actor_activation_std
				       << "," << model_manager->GetCurrentLearningRate()
				       << "," << (double)(time_get_impl() - training_start) / time_freq()
				       << "," << (cumulative_time_to_decide / (float)update_tick_delta)
				       << "," << (cumulative_time_to_tick / (float)update_tick_delta)
				       << "," << (cumulative_time_rest / (float)update_tick_delta)
				       << "," << cumulative_time_pre_forward / (float)update_tick_delta
				       << "," << cumulative_time_forward / (float)update_tick_delta
				       << "," << cumulative_time_normal / (float)update_tick_delta
				       << "," << cumulative_time_to_cpu / (float)update_tick_delta
				       << "," << cumulative_time_process_last / (float)update_tick_delta
				       // Print minimal entropies
				       << "," << stats.min_entropy
				       << "," << stats.min_angle_entropy
				       << "," << stats.min_hook_entropy
				       << "," << stats.min_hammer_entropy
				       << "," << stats.min_direction_entropy
				       // Print maximum entropies
				       << "," << stats.max_entropy
				       << "," << stats.max_angle_entropy
				       << "," << stats.max_hook_entropy
				       << "," << stats.max_hammer_entropy
				       << "," << stats.max_direction_entropy
				       // Print count ticks with new/old
				       << "," << count_ticks_with_current
				       << "," << count_ticks_with_old
				       << "," << cumulative_time_to_update
						// Policy Probability Ratio
				       << "," << stats.mean_ratio
				       << "," << stats.std_ratio
				       << "," << stats.min_ratio
				       << "," << stats.max_ratio
				       // Approximate KL Divergence
				       << "," << stats.approx_kl
				       << "," << engagement.HookStarts
				       << "," << engagement.FirstContacts
				       << "," << engagement.Returns
				       << "," << engagement.CreditedGoals
				       << endl;
				dbg_msg("neuralnetwork",\
					"Avg. first/second bot score: %f/%f "\
					"Avg. freeze time: %.2f "\
					"Avg ball abs vel: %.2f "\
					" Avg ball vel(x) : % f "\
					"Avg first/second bot reward: %.2f/%.2f "\
					"Avg/Cumulative ball hits: %.2f/%.0f "\
					"TPS: %d "\
					"Avg. Training/Actor/Critic Loss: %f/%f/%f "\
					"Avg. Entropy: %f "\
					"Episodes: %d/%d "\
					"Updates: %d", \
					avg_first_bot_score, avg_second_bot_score, \
					avg_freeze_time, \
					avg_ball_abs_vel, \
					avg_ball_vel_x, \
					avg_first_bot_reward, avg_second_bot_reward, \
					avg_ball_hits, cumulative_ball_hits, \
					ticks_per_second, \
					stats.avg_training_loss, stats.avg_actor_loss, stats.avg_critic_loss, \
					stats.avg_entropy, \
					(int)count_episodes, (int)count_episodes_processed, \
					count_updated);
					
				/*cout << "Avg. reward: " << avg_reward << " TPS: " << ticks_per_second << " Avg. Training Loss: " << avg_training_loss
					    << " Dies: " << dies << " Episodes: " << count_episodes << "/" << count_episodes_processed << " Updates: " << count_every_update
					    << " Avg. distance: " << avg_dist << " Avg. valid distance: " << avg_valid_dist << endl;*/
				first_bot_cumulative_score \
				= second_bot_cumulative_score \
				= first_bot_cumulative_reward \
				= second_bot_cumulative_reward \
				= highest_reward_per_tick \
				= cumulative_ball_hits \
				= freeze_cumulative_time \
				= cumulative_ball_speed_x \
				= cumulative_ball_abs_speed \
				= cumulative_time_to_update \
				= cumulative_time_to_decide \
				= cumulative_time_to_tick \
				= cumulative_time_rest \
				= cumulative_time_pre_forward \
				= cumulative_time_forward \
				= cumulative_time_normal \
				= cumulative_time_normal \
				= cumulative_time_to_cpu \
				= cumulative_time_process_last \
				= current_bot_cumulative_score \
				= old_bot_cumulative_score \
				= completed_matches \
				= ball_samples \
				= count_episodes_with_old \
				= count_ticks_with_current \
				= count_ticks_with_old \
				= 0;
			}
			engagement = {};
			respawn_all = true;
			// cout << "Time to update: " << (float)(time_get_impl() - update_time) / (float)time_freq() << endl;
			//printf("end\n");
			/*if(updated && count_updated % 20 == 1 && model_manager->IsTraining())
			{
				char aFilename[IO_MAX_PATH_LENGTH];
				str_format(aFilename, sizeof(aFilename), "%s_%d_%llu.demo", m_pServer->m_aCurrentMap, m_pServer->m_NetServer.Address().port, time_get_impl());
				string path_demo = "train\\" + dir_name + "\\demos\\" + aFilename;
				int ret = demo_recorder->Start(m_pStorage, m_pConsole, path_demo.c_str(), m_pGameContext->NetVersion(), m_pServer->m_aCurrentMap, &m_pServer->m_aCurrentMapSha256[CServer::MAP_TYPE_SIX], m_pServer->m_aCurrentMapCrc[CServer::MAP_TYPE_SIX], "server", m_pServer->m_aCurrentMapSize[CServer::MAP_TYPE_SIX], m_pServer->m_apCurrentMapData[CServer::MAP_TYPE_SIX]);
			}*/
			decide_time = std::chrono::high_resolution_clock::now();
			//printf("Updating done\n");
		}
	}

	//printf("21\n");
	/*auto now = std::chrono::high_resolution_clock::now();
	cumulative_time_to_tick += std::chrono::duration_cast<std::chrono::duration<float>>(now - decide_time).count() * 1000.f;*/
	//cout << "Time to tick: " << (float)(now - decide_time) / (float)time_freq() << endl;
	decide_time = std::chrono::high_resolution_clock::now();
}
