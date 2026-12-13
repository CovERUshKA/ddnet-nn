#pragma once

#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace Volleyball
{
// Run one batch at a time from the game thread. The caller also runs one shard.
class PhysicsWorkers
{
	std::mutex m_Mutex;
	std::condition_variable m_Ready, m_Finished;
	std::vector<std::thread> m_Workers;
	std::function<void(size_t)> m_Job;
	size_t m_Count = 0, m_Generation = 0, m_Pending = 0;
	const size_t m_Threads;
	bool m_Stop = false;

	void Work(size_t Shard)
	{
		for(size_t i = Shard; i < m_Count; i += m_Threads)
			m_Job(i);
	}

	void Worker(size_t Shard)
	{
		std::unique_lock<std::mutex> Lock(m_Mutex);
		size_t Generation = 0;
		while(true)
		{
			m_Ready.wait(Lock, [&] { return m_Stop || m_Generation != Generation; });
			if(m_Stop)
				return;
			Generation = m_Generation;
			Lock.unlock();
			Work(Shard);
			Lock.lock();
			if(--m_Pending == 0)
				m_Finished.notify_one();
		}
	}

	void Shutdown()
	{
		{
			std::lock_guard<std::mutex> Lock(m_Mutex);
			m_Stop = true;
		}
		m_Ready.notify_all();
		for(auto &Thread : m_Workers)
			Thread.join();
	}

public:
	explicit PhysicsWorkers(size_t Threads) :
		m_Threads(Threads > 0 ? Threads : 1)
	{
		try
		{
			for(size_t i = 1; i < m_Threads; ++i)
				m_Workers.emplace_back([this, i] { Worker(i); });
		}
		catch(...)
		{
			Shutdown();
			throw;
		}
	}

	~PhysicsWorkers() { Shutdown(); }

	void Run(size_t Count, std::function<void(size_t)> Job)
	{
		{
			std::lock_guard<std::mutex> Lock(m_Mutex);
			m_Job = std::move(Job);
			m_Count = Count;
			m_Pending = m_Workers.size();
			++m_Generation;
		}
		m_Ready.notify_all();
		Work(0);
		std::unique_lock<std::mutex> Lock(m_Mutex);
		m_Finished.wait(Lock, [&] { return m_Pending == 0; });
		m_Job = {};
	}
};
}
