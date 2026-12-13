#include "VolleyballRewards.h"
#include <cassert>
#include <cmath>
#include <set>
#include <chrono>

using namespace Volleyball;

int main()
{
	Benchmark b;
	assert(!b.Active() && !b.Complete());
	b.Round = 0;
	for(int r = 0; r < Benchmark::Rounds; ++r)
	{
		for(int c = 0; c < Benchmark::Courts; c += 2)
		{
			assert(b.Opening(c) == b.Opening(c + 1));
			b.Observe(c, 2, false);
			b.Observe(c, 1, false); // Only the first point counts.
			b.Observe(c + 1, 2, false);
		}
		const bool advanced = b.Advance();
		assert(advanced);
	}
	assert(!b.Active() && b.Complete() && b.Wins == 48 && b.Losses == 48);
	b.Invalid = true;
	assert(!b.Complete());
	Benchmark timeout;
	timeout.Round = 0;
	timeout.Observe(0, 0, false);
	assert(!timeout.Draws);
	timeout.Elapsed = Benchmark::Duration - 1;
	timeout.Observe(0, 0, false);
	assert(timeout.Draws == 1);
	for(const auto &score : b.Scores)
		assert(score.Wins == 12 && score.Losses == 12);
	Standings table;
	assert(table.Tier("hard") == -1);
	const std::string a = "rated/a.pt", c = "previous/c.pt", d = "previous/d.pt";
	table.History = {{a, Standings::Anchor, 100, {72, 0, 0}, -1}, {c, Standings::Anchor, 110, {72, 0, 0}, -1}};
	table.Fit();
	assert(std::isfinite(table.Rating(a)) && std::abs(table.Rating(a) - table.Rating(c)) < 0.001);
	table.History.push_back({c, a, 110, {20, 0, 4}, 0});
	table.History.push_back({d, c, 120, {22, 0, 2}, 1});
	table.Fit();
	assert(table.Rating(d) > table.Rating(c) && table.Rating(c) > table.Rating(a));
	assert(table.Rating(d) > 2245 && table.Rating(Standings::Anchor) == 1500);
	assert(table.Tier("hard") == 0 && table.Tier("medium") == 1 && table.Tier("easy") == 2);
	auto plan = table.Schedule(130, "");
	assert(std::set<std::string>(plan.begin(), plan.end()).size() == 4);
	for(const auto &file : table.Schedule(135, c))
		assert(!file.empty() && file != c);
	Standings draws;
	draws.History.push_back({a, Standings::Anchor, 100, {0, 24, 0}, 0});
	draws.Fit();
	assert(draws.Rating(a) == 1500);
	Matchmaking pool;
	pool.Cache = {a, c};
	for(int n = 0; n < 100; ++n)
	{
		pool.Records[a].Add(true, 100);
		pool.Records[c].Add(false, 100);
	}
	const auto p = pool.Probabilities(100);
	assert(p[1] > 0.75 && p[0] >= 0.15 && std::abs(p[0] + p[1] - 1.) < 1e-8);
	assert(std::abs(pool.Probabilities(2000)[0] - 0.5) < 1e-5);
	pool.Enabled = false;
	assert(pool.Probabilities(100)[0] == 0.5);

	namespace fs = std::filesystem;
	const auto root = fs::temp_directory_path() / ("volley-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
	fs::create_directories(root / "previous");
	fs::create_directories(root / "rated");
	for(const auto &name : {a, c, d})
		std::ofstream(root / name) << "test";
	std::ofstream(root / "ratings.csv") << "Model,Step,Wins,Draws,Losses,Elo,Anchor step,Difficulty\n"
		<< a << ",100,72,0,0,2245,100,hard\n";
	Standings loaded;
	loaded.Load(root.string());
	assert(loaded.History.size() == 1 && loaded.NeedsGames(a));
	table.Write(root.string(), 100);
	loaded.Load(root.string());
	assert(loaded.History.size() == 4 && loaded.Latest == d && !loaded.NeedsGames(c));
	assert(std::abs(loaded.Rating(c) - table.Rating(c)) < 1e-6);
	pool.Save(root.string(), 100);
	Matchmaking restored;
	restored.Load(root.string());
	assert(restored.Records.size() == 2 && restored.Records.at(a).Score(100) > 0.8);
	fs::remove_all(root);
	StatsHistory stats;
	std::istringstream prior("Policy step,Anchor Elo,Time since start,Custom\r\n0,1550,23,9\r\n1,,37,5\r\n1,,38,7\n2,1500,45,2\n3,broken\n");
	std::ostringstream output;
	stats.Begin(output, {"Policy step", "Time since start", "League Elo", "Anchor Elo"}, prior, 2);
	assert(stats.Rows == 2 && stats.Skipped == 3 && stats.Seconds == 37 && stats.Padding == ",");
	assert(output.str() == "Policy step,Time since start,League Elo,Anchor Elo,Custom\n0,23,,1550,9\n1,37,,,5\n");
	std::ifstream fresh;
	std::ostringstream empty;
	stats.Begin(empty, {"Policy step"}, fresh, 0);
	assert(stats.Rows == 0 && stats.Seconds == 0 && empty.str() == "Policy step\n");
	const bool none[2] = {};
	const bool both[2] = {true, true};
	for(int side = 0; side < 2; ++side)
	{
		const float dir = side ? -1.f : 1.f;
		const bool me[2] = {side == 0, side == 1};
		const bool other[2] = {side == 1, side == 0};
		Rally r;
		Metrics m;
		auto pay = [&]() { return r.Consume(side, false, false); };
		for(int j = 0; j < 100; ++j)
			r.Tick(0, false, true, 0, none, none, m);
		assert(pay() == 0);
		for(int j = 0; j < 2000; ++j)
		{
			r.CheckServe(173, 110, 1.f);
			r.CheckServe(side ? 184 : 162, 116, 0.f);
		}
		assert(std::abs(pay() + 0.75f) < 0.0001f);
		assert(r.Consume(1 - side, false, false) == 0);
		r = {};
		for(int j = 0; j < 16; ++j)
			r.CheckServe(173, 110, 0.f);
		assert(pay() == -0.015f && r.Consume(1 - side, false, false) == -0.015f);
		r.Tick(0, false, true, 0, none, me, m);
		r.CheckServe(173, 110, 0.f);
		r.Tick(0, false, true, 0, none, none, m);
		assert(pay() == 0.5f && m.HookStarts == 1);
		for(int j = 0; j < 100; ++j)
			r.Tick(0, false, true, 0, none, me, m);
		assert(pay() == 0 && m.HookStarts == 2 && m.FirstContacts == 1);
		r.Tick(0, false, true, 0, me, none, m);
		r.Tick(0, false, true, 0, me, none, m);
		assert(pay() == 1.5f && m.HammerHits == 2);
		r.Tick(dir, false, true, 0, none, none, m);
		r.Tick(dir, true, false, 0, none, none, m);
		assert(pay() == 0);
		r.Tick(dir, true, true, 0, none, none, m);
		r.Tick(dir, true, true, 0, none, none, m);
		assert(pay() == 2.f && m.Returns == 1);
		r.Tick(dir, false, true, 0, none, other, m);
		for(int j = 0; j < 3; ++j)
			r.Tick(0, true, true, 2 - side, none, none, m);
		assert(pay() == 10 && m.CreditedGoals == 1);
		assert(r.Consume(1 - side, false, false) == -9.5f);
		r = {};
		r.Tick(0, false, true, 0, none, both, m);
		assert(pay() == 0.5f);
		r.Tick(dir, true, true, 0, none, none, m);
		assert(pay() == 0);
		r = {};
		r.Tick(0, false, true, 2 - side, none, none, m);
		assert(pay() == 0 && r.Consume(1 - side, false, false) == -10);
		assert(r.Consume(side, true, true) == -0.5f);
		assert(r.Consume(side, true, false) == -0.35f);
		r = {};
		r.Progress(side, 13, 1, true, false);
		for(int j = 0; j < 20; ++j)
		{
			r.Progress(side, 1, 1, true, false);
			r.Progress(side, 12, 1, true, false);
		}
		assert(pay() == 0.5f);
		for(int j = 0; j < 20; ++j)
		{
			r.Tick(0, false, true, 0, me, none, m);
			r.Progress(side, 1, 1, true, false);
			r.Progress(side, 1, 17, true, false);
		}
		assert(pay() == 3.f); // first contact + three diminishing hits + capped lift
		r = {};
		r.Progress(side, 7, 0, true, false);
		r.Progress(side, 1, 0, true, true);
		assert(pay() == 0.f);

		Evaluation eval;
		int completed = 0;
		r = {};
		r.Goal = side + 1;
		for(int j = 0; j < 50; ++j)
			assert(eval.Observe(r, side, completed, 1, false));
		assert(eval.Trials == 3 && eval.Conceded == 3 && eval.Decisions == 3 && eval.Score() == -3);
		completed = 0;
		r = {};
		for(int j = 1; j < 60; ++j)
			assert(!eval.Observe(r, side, completed, j, false));
		assert(eval.Observe(r, side, completed, 60, false));
		r.Goal = 2 - side;
		assert(eval.Observe(r, side, completed, 1, false));
		assert(eval.Goals == 0);
		r.Players[side].Touched = r.Players[side].Returned = true;
		assert(eval.Observe(r, side, completed, 1, false));
		assert(eval.Trials == 6 && eval.Goals == 1 && eval.Contacts == 1 && eval.Returns == 1);
		assert(eval.Score() > -2 && eval.Score() < -1);
	}
}
