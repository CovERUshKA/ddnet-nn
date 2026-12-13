#pragma once

// One instance per court. Physics events are accumulated until the next policy decision.
namespace Volleyball
{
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
		bool Hammered = false;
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
				p.Pending += 1.f;
				p.Touched = true;
				++stats.FirstContacts;
			}
			if(hit[i] && !p.Hammered)
			{
				p.Pending += 0.4f;
				p.Hammered = true;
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
			Players[loser].Pending -= 6.f;
			// A defender's failed save must not erase the attacker's contribution.
			if(Players[1 - loser].Touched)
			{
				Players[1 - loser].Pending += 6.f;
				++stats.CreditedGoals;
			}
			return;
		}
		if(!inCourt || !aboveNet || LastTouch < 0)
			return;
		auto &p = Players[LastTouch];
		if(p.CanReturn && !p.Returned && (LastTouch == 0 ? x : -x) > 0.5f)
		{
			p.Pending += 1.5f;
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

	float Consume(int index, bool enteredFreeze, bool fell)
	{
		auto &p = Players[index];
		const float reward = p.Pending - (fell ? 0.25f : enteredFreeze ? 0.1f : 0.f);
		p.Pending = 0.f;
		return reward;
	}
};
}
