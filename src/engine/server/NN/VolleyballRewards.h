#pragma once
#include <algorithm>
#include <cmath>
#include <array>
#include <cstdlib>
#include <map>
#include <numeric>
#include <random>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// One instance per court. Physics events are accumulated until the next policy decision.
namespace Volleyball
{
struct Results
{
	int Wins = 0, Draws = 0, Losses = 0;
	int Games() const { return Wins + Draws + Losses; }
	double Points() const { return Wins + 0.5 * Draws; }
};

struct Benchmark : Results
{
	static constexpr int Courts = 6, Blocks = 4, PerBlock = 4, Rounds = Blocks * PerBlock;
	static constexpr int Duration = 120, Interval = 10;
	int Round = -1, Elapsed = 0, Timeouts = 0;
	bool Done[Courts] = {};
	bool Invalid = false;
	Results Scores[Blocks] = {};
	std::array<std::string, Blocks> Opponents{};

	bool Active() const { return Round >= 0 && Round < Rounds; }
	bool Complete() const { return !Invalid && Games() == Courts * Rounds; }
	int Block() const { return Round / PerBlock; }
	// Each opponent faces the same four rounds, covering both sides at shallow and deep starts.
	int Opening(int court) const
	{
		const int round = Round % PerBlock;
		const int depth = round < 2 ? 0 : 7;
		return (2 * depth + round % 2) * (Courts / 2) + court / 2;
	}
	void Observe(int court, int goal, bool ended)
	{
		if(!Active() || Done[court] || (!goal && !ended && Elapsed + 1 < Duration))
			return;
		Done[court] = true;
		Results &score = Scores[Block()];
		if(!goal)
		{
			++Draws;
			++score.Draws;
			if(!ended)
				++Timeouts;
		}
		else if(goal == 2 - court % 2)
		{
			++Wins;
			++score.Wins;
		}
		else
		{
			++Losses;
			++score.Losses;
		}
	}
	bool Advance()
	{
		if(++Elapsed < Duration && !std::all_of(Done, Done + Courts, [](bool done) { return done; }))
			return false;
		Elapsed = 0;
		++Round;
		for(auto &done : Done)
			done = false;
		return true;
	}
};

inline void Publish(std::ofstream &out, const std::string &path)
{
	out.close();
	if(!out)
		throw std::runtime_error("Cannot write " + path);
	std::filesystem::rename(path + ".tmp", path);
}

struct Standings
{
	static constexpr const char *Anchor = "anchor_model.pt";
	struct Match
	{
		std::string A, B;
		int Step;
		Results Score;
		int Block; // -1 marks an imported 72-trial anchor result.
		bool Previous = false, Leader = false;
	};
	struct Entry
	{
		std::string File;
		int Step = -1;
		Results Total;
		double Elo = 1500;
	};
	std::vector<Match> History;
	std::vector<Entry> Rows;
	std::map<std::string, double> Ratings;
	std::string Latest;

	bool Contains(const std::string &file) const { return Ratings.count(file) != 0; }
	double Rating(const std::string &file) const
	{
		auto it = Ratings.find(file);
		return it == Ratings.end() ? 1500. : it->second;
	}
	bool NeedsGames(const std::string &file) const
	{
		for(const auto &m : History)
			if(m.A == file && m.Block >= 0)
				return false;
		return true;
	}

	// Fit the full graph in log-odds units. Node zero fixes the origin.
	// A weak Gaussian prior keeps undefeated and winless players finite.
	void Fit()
	{
		struct Edge { int A, B; double Games, Points, Weight; };
		std::vector<Edge> edges;
		std::map<std::string, int> ids{{Anchor, 0}};
		std::vector<Entry> nodes{{Anchor, -1, {}, 1500}};
		auto id = [&](const std::string &name) {
			auto inserted = ids.emplace(name, static_cast<int>(nodes.size()));
			if(inserted.second)
				nodes.push_back({name, -1, {}, 1500});
			return inserted.first->second;
		};
		Latest.clear();
		for(const auto &m : History)
		{
			const int a = id(m.A), b = id(m.B);
			if(m.Step >= 0)
			{
				nodes[a].Step = m.Step;
				Latest = m.A;
			}
			auto &x = nodes[a].Total;
			auto &y = nodes[b].Total;
			x.Wins += m.Score.Wins;
			x.Draws += m.Score.Draws;
			x.Losses += m.Score.Losses;
			y.Wins += m.Score.Losses;
			y.Draws += m.Score.Draws;
			y.Losses += m.Score.Wins;
			edges.push_back({a, b, double(m.Score.Games()), m.Score.Points(), 0.});
		}
		using Vec = std::vector<double>;
		const auto n = nodes.size();
		constexpr double ridge = 0.02;
		Vec skill(n), gradient(n), diag(n), direction(n), residual(n), scaled(n), product(n), delta(n);
		const double scale = 400. / std::log(10.);
		auto dot = [](const Vec &a, const Vec &b) { return std::inner_product(a.begin()+1, a.end(), b.begin()+1, 0.); };
		// Newton steps with sparse, diagonally preconditioned conjugate gradients.
		for(int iteration = 0; iteration < 25; ++iteration)
		{
			for(size_t i = 0; i < n; ++i)
			{
				gradient[i] = -ridge * skill[i];
				diag[i] = ridge;
				delta[i] = 0.;
			}
			for(auto &e : edges)
			{
				const double p = 1. / (1. + std::exp(skill[e.B] - skill[e.A]));
				const double error = e.Points - e.Games * p;
				gradient[e.A] += error;
				gradient[e.B] -= error;
				e.Weight = e.Games * p * (1. - p);
				diag[e.A] += e.Weight;
				diag[e.B] += e.Weight;
			}
			residual = gradient;
			for(size_t i = 1; i < n; ++i)
				direction[i] = scaled[i] = residual[i] / diag[i];
			double norm = dot(residual, scaled);
			const double tolerance = std::max(1e-16, norm * 1e-12);
			for(int k = 0; k < 100 && norm > tolerance; ++k)
			{
				product[0] = 0.;
				for(size_t i = 1; i < n; ++i)
					product[i] = ridge * direction[i];
				for(const auto &e : edges)
				{
					const double d = e.Weight * (direction[e.A] - direction[e.B]);
					product[e.A] += d;
					product[e.B] -= d;
				}
				const double alpha = norm / dot(direction, product);
				for(size_t i = 1; i < n; ++i)
				{
					delta[i] += alpha * direction[i];
					residual[i] -= alpha * product[i];
					scaled[i] = residual[i] / diag[i];
				}
				const double next = dot(residual, scaled);
				for(size_t i = 1; i < n; ++i)
					direction[i] = scaled[i] + (next / norm) * direction[i];
				norm = next;
			}
			double largest = 0.;
			for(double d : delta)
				largest = std::max(largest, std::abs(d));
			for(size_t i = 1; i < n; ++i)
				skill[i] += delta[i] / std::max(1., largest / 2.);
			if(largest < 1e-7)
				break;
		}
		Ratings.clear();
		Rows.clear();
		for(size_t i = 1; i < n; ++i)
		{
			nodes[i].Elo = 1500. + scale * skill[i];
			Ratings[nodes[i].File] = nodes[i].Elo;
			Rows.push_back(nodes[i]);
		}
		std::stable_sort(Rows.begin(), Rows.end(), [](const Entry &a, const Entry &b) { return a.Elo > b.Elo; });
	}

	std::array<std::string, Benchmark::Blocks> Schedule(int step, const std::string &exclude) const
	{
		std::mt19937 rng(static_cast<unsigned>(step) ^ 0x4c454147u);
		std::vector<std::string> pool;
		for(const auto &row : Rows)
			if(row.File != exclude)
				pool.push_back(row.File);
		std::array<std::string, Benchmark::Blocks> plan{};
		// Reserve the latest opponent if it is also the leader.
		auto take = [&](int index, std::string file) {
			auto it = std::find(pool.begin(), pool.end(), file);
			if(it != pool.end())
			{
				plan[index] = *it;
				pool.erase(it);
			}
		};
		if(!pool.empty())
			take(0, pool.front());
		take(1, Latest);
		if(plan[1].empty() && !pool.empty())
		{
			for(auto it = History.rbegin(); it != History.rend() && plan[1].empty(); ++it)
				if(it->Step >= 0)
					take(1, it->A);
		}
		if(!pool.empty())
		{
			const double target = Rating(exclude.empty() ? Latest : exclude);
			std::vector<double> weights;
			for(const auto &file : pool)
				weights.push_back(std::exp(-std::abs(Rating(file) - target) / 120.));
			take(2, pool[std::discrete_distribution<size_t>(weights.begin(), weights.end())(rng)]);
		}
		if(pool.size() < static_cast<size_t>(std::count(plan.begin(), plan.end(), std::string{})))
			pool.push_back(Anchor);
		std::shuffle(pool.begin(), pool.end(), rng);
		for(auto &file : plan)
			if(file.empty() && !pool.empty())
			{
				file = pool.back();
				pool.pop_back();
			}
		for(int i = 0; i < Benchmark::Blocks; ++i)
			if(plan[i].empty())
				plan[i] = plan[i % 2].empty() ? Anchor : plan[i % 2];
		return plan;
	}

	int Tier(const std::string &name) const
	{
		if(Rows.empty())
			return -1;
		if(name == "hard")
			return 0;
		const double high = Rows.front().Elo, low = Rows.back().Elo;
		if(high - low < 0.01)
			return -1;
		if(name == "easy")
			return static_cast<int>(Rows.size()) - 1;
		int middle = -1;
		for(int i = 1; i < static_cast<int>(Rows.size()); ++i)
		{
			const double value = Rows[i].Elo;
			if(value - low > 0.01 && high - value > 0.01 && (middle < 0 ||
				std::abs(2 * value - high - low) < std::abs(2 * Rows[middle].Elo - high - low)))
				middle = i;
		}
		return middle;
	}

	void Load(const std::string &folder)
	{
		History.clear();
		const bool legacy = !std::filesystem::exists(folder + "/matches.csv");
		std::ifstream csv(folder + (legacy ? "/ratings.csv" : "/matches.csv"));
		if(!legacy && !csv)
			throw std::runtime_error("Cannot read league history");
		std::string line;
		std::getline(csv, line);
		auto valid = [&](const std::string &file) {
			return (file.rfind("previous/", 0) == 0 || file.rfind("rated/", 0) == 0) &&
				file.find("..") == std::string::npos && file.find_first_of("\\:", 0) == std::string::npos &&
				std::filesystem::is_regular_file(folder + "/" + file);
		};
		while(std::getline(csv, line))
		{
			std::istringstream row(line);
			Match m{};
			std::getline(row, m.A, ',');
			if(legacy)
			{
				m.B = Anchor;
				m.Block = -1;
			}
			else
				std::getline(row, m.B, ',');
			char sep;
			auto &s = m.Score;
			if(!(row >> m.Step >> sep >> s.Wins >> sep >> s.Draws >> sep >> s.Losses) ||
				(!legacy && !(row >> sep >> m.Block)) || m.Block < -1 || m.Block >= Benchmark::Blocks ||
				s.Wins < 0 || s.Draws < 0 || s.Losses < 0 ||
				static_cast<long long>(s.Wins) + s.Draws + s.Losses != (m.Block < 0 ? 72 : 24) ||
				m.A == m.B || !valid(m.A) || (m.B != Anchor && !valid(m.B)))
				throw std::runtime_error("Invalid league result or missing checkpoint: " + line);
			if(!legacy && !(row >> sep >> m.Previous >> sep >> m.Leader))
				throw std::runtime_error("Missing league matchup roles");
			History.push_back(m);
		}
		if(legacy)
			std::stable_sort(History.begin(), History.end(), [](const Match &a, const Match &b) { return a.Step < b.Step; });
		Fit();
	}

	void Write(const std::string &folder, int anchorStep) const
	{
		const auto log = folder + "/matches.csv";
		std::ofstream matches(log + ".tmp");
		matches << "Model,Opponent,Step,Wins,Draws,Losses,Block,Previous,Leader\n";
		for(const auto &m : History)
			matches << m.A << ',' << m.B << ',' << m.Step << ',' << m.Score.Wins << ',' << m.Score.Draws << ',' << m.Score.Losses << ',' << m.Block << ',' << m.Previous << ',' << m.Leader << '\n';
		Publish(matches, log);
		const auto path = folder + "/ratings.csv";
		std::ofstream out(path + ".tmp");
		out << "Model,Step,Wins,Draws,Losses,Elo,Anchor step,Difficulty\n";
		const int easy = Tier("easy"), medium = Tier("medium");
		for(int i = 0; i < static_cast<int>(Rows.size()); ++i)
		{
			const auto &e = Rows[i];
			out << e.File << ',' << e.Step << ',' << e.Total.Wins << ',' << e.Total.Draws << ',' << e.Total.Losses
			    << ',' << e.Elo << ',' << anchorStep << ','
			    << (i == 0 ? "hard" : i == easy ? "easy" : i == medium ? "medium" : "") << '\n';
		}
		Publish(out, path);
	}
};

// PFSP uses the learner's recent point share against each training opponent.
// These noisy rollout outcomes never enter the deterministic league results.
struct Matchmaking
{
	struct Record
	{
		double Points = 0., Games = 0.;
		int Step = 0;
		double Score(int step) const
		{
			const double decay = std::exp(-std::max(0, step - Step) / 100.);
			return (Points * decay + 4.) / (Games * decay + 8.);
		}
		void Add(bool win, int step)
		{
			const double decay = 0.97 * std::exp(-std::max(0, step - Step) / 100.);
			Points = Points * decay + (win ? 1. : 0.);
			Games = Games * decay + 1.;
			Step = step;
		}
	};
	std::map<std::string, Record> Records;
	std::vector<std::string> Cache;
	std::mt19937 Rng{3112};
	bool Enabled = true;

	std::vector<double> Probabilities(int step) const
	{
		std::vector<double> p;
		for(const auto &name : Cache)
		{
			const auto it = Records.find(name);
			const double score = it == Records.end() ? 0.5 : it->second.Score(step);
			p.push_back((1. - score) * (1. - score));
		}
		const double sum = std::accumulate(p.begin(), p.end(), 0.);
		for(double &value : p)
			value = Enabled && sum > 0. ? 0.30 / p.size() + 0.70 * value / sum : 1. / p.size();
		return p;
	}

	void Load(const std::string &folder)
	{
		Records.clear();
		std::ifstream in(folder + "/pfsp.csv");
		std::string line;
		std::getline(in, line);
		while(std::getline(in, line))
		{
			std::istringstream row(line);
			std::string name;
			std::getline(row, name, ',');
			Record r;
			char sep;
			if(row >> r.Points >> sep >> r.Games >> sep >> r.Step && r.Points >= 0. && r.Games >= r.Points && r.Games <= 35.)
				Records[name] = r;
		}
	}
	void Save(const std::string &folder, int step) const
	{
		const auto path = folder + "/pfsp.csv";
		std::ofstream out(path + ".tmp");
		out << "Opponent,Weighted points,Weighted games,Last step,Recent score,Next probability\n";
		auto p = Probabilities(step);
		auto rows = Records;
		for(const auto &file : Cache)
			rows.try_emplace(file);
		for(const auto &item : rows)
		{
			const auto &r = item.second;
			auto pos = std::find(Cache.begin(), Cache.end(), item.first);
			out << item.first << ',' << r.Points << ',' << r.Games << ',' << r.Step << ',' << r.Score(step)
			    << ',' << (pos == Cache.end() ? 0. : p[pos - Cache.begin()]) << '\n';
		}
		Publish(out, path);
	}
};

// V3 stats are unquoted numeric CSV. Match columns by name so new fields
// can be added without shifting any old measurements.
struct StatsHistory
{
	double Seconds = 0.;
	int Rows = 0, Skipped = 0;
	std::string Padding;
	static std::vector<std::string> Fields(std::string line)
	{
		if(!line.empty() && line.back() == '\r')
			line.pop_back();
		std::vector<std::string> result;
		size_t start = 0;
		for(;;)
		{
			const auto comma = line.find(',', start);
			result.push_back(line.substr(start, comma - start));
			if(comma == std::string::npos)
				return result;
			start = comma + 1;
		}
	}
	void Begin(std::ostream &out, std::vector<std::string> columns, std::istream &in, int resumeStep)
	{
		*this = {};
		std::string line;
		std::vector<std::string> source;
		if(std::getline(in, line))
		{
			if(line.compare(0, 3, "\xEF\xBB\xBF") == 0)
				line.erase(0, 3);
			source = Fields(line);
			for(const auto &name : source)
				if(std::find(columns.begin(), columns.end(), name) == columns.end())
				{
					columns.push_back(name);
					Padding += ',';
				}
		}
		auto index = [&](const std::string &name) {
			return size_t(std::find(source.begin(), source.end(), name) - source.begin());
		};
		const auto step = index("Policy step"), seconds = index("Time since start");
		std::vector<size_t> mapping;
		for(const auto &name : columns)
		{
			out << (mapping.empty() ? "" : ",") << name;
			mapping.push_back(index(name));
		}
		out << '\n';
		long previous = -1;
		while(std::getline(in, line))
		{
			auto values = Fields(line);
			if(values.size() != source.size() || step >= values.size())
			{
				++Skipped;
				continue;
			}
			char *end = nullptr;
			const long current = std::strtol(values[step].c_str(), &end, 10);
			if(end == values[step].c_str() || *end || current <= previous || current >= resumeStep)
			{
				++Skipped;
				continue;
			}
			if(seconds < values.size())
			{
				const double t = std::strtod(values[seconds].c_str(), &end);
				if(!*end && std::isfinite(t))
					Seconds = std::max(Seconds, t);
			}
			for(size_t i = 0; i < mapping.size(); ++i)
			{
				if(i)
					out << ',';
				if(mapping[i] < values.size())
					out << values[mapping[i]];
			}
			out << '\n';
			previous = current;
			++Rows;
		}
		out.flush();
		if(!out || in.bad())
			throw std::runtime_error("Unable to migrate volleyball stats.csv");
	}
};

struct Metrics
{
	int HammerHits = 0;
	int HookStarts = 0;
	int FirstContacts = 0;
	int Returns = 0;
	int CreditedGoals = 0;
};

struct Rally
{
	struct Player
	{
		int IdleDecisions = 0;
		bool Hooked = false;
		bool Touched = false;
		int HitsPaid = 0;
		float BestDistance = -1.f;
		float BestHeight = -1.f;
		float ApproachPaid = 0.f;
		float LiftPaid = 0.f;
		bool Returned = false;
		bool CanReturn = false;
		float Pending = 0.f;
	};

	Player Players[2];
	int LastTouch = -1;
	int Goal = 0;

	// x is in tiles relative to net center. Positive points toward the right.
	void Tick(float x, bool aboveNet, bool inCourt, int goal, const bool hit[2], const bool hooked[2], Metrics &stats)
	{
		if(Goal)
			return; // The teleport flag persists until the decision consumes it.

		// If both tees make contact simultaneously, neither gets exclusive control.
		bool active[2] = {};
		for(int i = 0; i < 2; ++i)
		{
			auto &p = Players[i];
			const bool grab = hooked[i] && !p.Hooked;
			p.Hooked = hooked[i];
			stats.HookStarts += grab;
			stats.HammerHits += hit[i];
			active[i] = hit[i] || hooked[i];
			if(!active[i])
				continue;
			if(!p.Touched)
			{
				p.Pending += 0.5f;
				p.Touched = true;
				++stats.FirstContacts;
			}
			// A real hammer impact is distinct from a held fire command.
			if(hit[i] && p.HitsPaid < 3)
			{
				p.Pending += 1.f / (1 << p.HitsPaid);
				++p.HitsPaid;
			}
			if(!goal && inCourt && (i == 0 ? x : -x) <= 0.5f)
				p.CanReturn = true;
		}
		if(active[0] || active[1])
			LastTouch = active[0] == active[1] ? -1 : (active[0] ? 0 : 1);

		if(goal == 1 || goal == 2)
		{
			Goal = goal;
			const int loser = goal - 1;
			Players[loser].Pending -= 10.f;
			// A defender's failed save must not erase the attacker's contribution.
			if(Players[1 - loser].Touched)
			{
				Players[1 - loser].Pending += 10.f;
				++stats.CreditedGoals;
			}
			return;
		}
		if(!inCourt || !aboveNet || LastTouch < 0)
			return;
		auto &p = Players[LastTouch];
		if(p.CanReturn && !p.Returned && (LastTouch == 0 ? x : -x) > 0.5f)
		{
			p.Pending += 2.f;
			p.Returned = true;
			++stats.Returns;
		}
	}

	// Only charge the serving side (both at center). Even a full timeout
	// costs at most 0.75 per tee, well below conceding a point.
	void CheckServe(int tileX, int tileY, float speed)
	{
		if(Goal || speed > 0.1f || Players[0].Touched || Players[1].Touched)
			return;
		const bool center = tileX == 173 && tileY == 110;
		for(int i = 0; i < 2; ++i)
		{
			if(!center && !(tileY == 116 && tileX == (i == 0 ? 162 : 184)))
				continue;
			auto &p = Players[i];
			if(++p.IdleDecisions > 15 && p.IdleDecisions <= 65)
				p.Pending -= 0.015f;
		}
	}

	// Only new progress pays. Moving back and forth cannot restore the budget.
	// Distances are in tiles, height increases upward.
	void Progress(int i, float distance, float height, bool defending, bool frozen)
	{
		auto &p = Players[i];
		if(Goal || frozen)
			return;
		if(defending && !p.Touched && distance <= 13.f)
		{
			if(p.BestDistance < 0.f)
				p.BestDistance = distance;
			const float gain = std::min(0.5f - p.ApproachPaid, 0.05f * std::max(0.f, p.BestDistance - distance));
			p.Pending += gain;
			p.ApproachPaid += gain;
			p.BestDistance = std::min(p.BestDistance, distance);
		}
		if(LastTouch == i && p.Touched)
		{
			if(p.BestHeight < 0.f)
				p.BestHeight = height;
			const float gain = std::min(0.75f - p.LiftPaid, 0.075f * std::max(0.f, height - p.BestHeight));
			p.Pending += gain;
			p.LiftPaid += gain;
			p.BestHeight = std::max(height, p.BestHeight);
		}
	}

	float Consume(int index, bool enteredFreeze, bool fell)
	{
		auto &p = Players[index];
		const float reward = p.Pending - (fell ? 0.5f : enteredFreeze ? 0.35f : 0.f);
		p.Pending = 0.f;
		return reward;
	}
};

// Each side has the same number of trials, even when one side loses immediately.
struct Evaluation
{
	static constexpr int TrialsPerCourt = 3;
	static constexpr int DecisionsPerTrial = 60;
	int Goals = 0, Conceded = 0, Contacts = 0, Returns = 0, Decisions = 0, Trials = 0;

	bool Observe(const Rally &rally, int side, int &completed, int elapsed, bool ended)
	{
		const bool reset = rally.Goal || ended || elapsed >= DecisionsPerTrial;
		if(completed < TrialsPerCourt)
		{
			++Decisions;
			if(reset)
			{
				const auto &player = rally.Players[side];
				Conceded += rally.Goal == side + 1;
				Goals += rally.Goal == 2 - side && player.Touched;
				Contacts += player.Touched;
				Returns += player.Returned;
				++Trials;
				++completed;
			}
		}
		return reset;
	}

	float Score() const
	{
		return Goals - Conceded + std::min(0.9f, 0.03f * Returns + 0.005f * Contacts);
	}
};
}
