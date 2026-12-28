#pragma once

#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace visual_slam
{

/** One stage of the pipeline: a thread that works through a queue in order. */
template <typename T>
class Worker
{
public:
  Worker(size_t capacity, std::function<void(T &)> work)
  : capacity_(capacity),
    work_(std::move(work)),
    thread_([this]() { run(); })
  {}

  ~Worker()
  {
    stop();
  }

  Worker(const Worker &) = delete;
  Worker & operator=(const Worker &) = delete;

  /** Queues an item; a full queue loses its oldest one, and false is returned. */
  bool push(T item)
  {
    bool dropped = false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if(queue_.size() >= capacity_)
      {
        queue_.pop_front();
        dropped = true;
      }
      queue_.push_back(std::move(item));
    }
    changed_.notify_one();
    return !dropped;
  }

  /** Finishes the current item, discards the waiting ones and joins the thread. */
  void stop()
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_requested_ = true;
    }
    changed_.notify_one();
    if(thread_.joinable())
    {
      thread_.join();
    }
  }

private:
  void run()
  {
    while(true)
    {
      std::unique_lock<std::mutex> lock(mutex_);
      changed_.wait(lock, [this]() { return stop_requested_ || !queue_.empty(); });
      if(stop_requested_)
      {
        return;
      }
      T item = std::move(queue_.front());
      queue_.pop_front();
      lock.unlock();
      work_(item);
    }
  }

  const size_t capacity_;
  const std::function<void(T &)> work_;
  std::mutex mutex_;
  std::condition_variable changed_;
  std::deque<T> queue_;
  bool stop_requested_{false};
  std::thread thread_;
};

}  // namespace visual_slam
