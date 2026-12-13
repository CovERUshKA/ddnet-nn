#include "VolleyballRewards.h"
#include <cassert>
#include <cmath>

using namespace Volleyball;

int main()
{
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
		assert(pay() == 1 && m.HookStarts == 1);
		for(int j = 0; j < 100; ++j)
			r.Tick(0, false, true, 0, none, me, m);
		assert(pay() == 0 && m.HookStarts == 2 && m.FirstContacts == 1);
		r.Tick(0, false, true, 0, me, none, m);
		r.Tick(0, false, true, 0, me, none, m);
		assert(pay() == 0.4f && m.HammerHits == 2);
		r.Tick(dir, false, true, 0, none, none, m);
		r.Tick(dir, true, false, 0, none, none, m);
		assert(pay() == 0);
		r.Tick(dir, true, true, 0, none, none, m);
		r.Tick(dir, true, true, 0, none, none, m);
		assert(pay() == 1.5f && m.Returns == 1);
		r.Tick(dir, false, true, 0, none, other, m);
		for(int j = 0; j < 3; ++j)
			r.Tick(0, true, true, 2 - side, none, none, m);
		assert(pay() == 6 && m.CreditedGoals == 1);
		assert(r.Consume(1 - side, false, false) == -5);
		r = {};
		r.Tick(0, false, true, 0, none, both, m);
		assert(pay() == 1);
		r.Tick(dir, true, true, 0, none, none, m);
		assert(pay() == 0);
		r = {};
		r.Tick(0, false, true, 2 - side, none, none, m);
		assert(pay() == 0 && r.Consume(1 - side, false, false) == -6);
		assert(r.Consume(side, true, true) == -0.25f);
		assert(r.Consume(side, true, false) == -0.1f);
	}
}
