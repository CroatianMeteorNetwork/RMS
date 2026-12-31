from __future__ import print_function

import math
import os
import sys
import traceback
import time
import functools
import hashlib
import multiprocessing
import multiprocessing.dummy
import pickle
import queue as queue_module
import re
import signal

from RMS.Pickling import savePickle, loadPickle
from RMS.Logger import getLogger, getLoggingQueue, initChildProcess
from RMS.Misc import AtomicFlag


from errno import EPIPE

# Python 3
try:
    broken_pipe_exception = BrokenPipeError

# Python 2
except NameError:
    broken_pipe_exception = IOError



# Get the logger from the main module
log = getLogger("rmslogger")


# How long to wait for a SafeValue lock before proceeding without it. A process that dies while
# holding the lock (OOM kill, terminate()) would otherwise wedge every other user forever
SAFE_VALUE_LOCK_TIMEOUT = 5.0

# How long all workers have to be idle (s) until the pool is closed although some results are missing
IDLE_WORKERS_TIMEOUT = 100


class SafeValue(object):
    """ Thread safe value. Uses locks.

    Source: http://eli.thegreenplace.net/2012/01/04/shared-counter-with-pythons-multiprocessing

    Lock acquisition is bounded: these counters are shared with worker processes that can be
    OOM-killed or terminated mid-update. If the lock cannot be acquired within
    SAFE_VALUE_LOCK_TIMEOUT, the operation proceeds without it - a possibly stale counter is
    vastly preferable to permanently wedging the pool management code.
    """

    def __init__(self, initval=0, minval=None, maxval=None):

        self.val = multiprocessing.Value('i', initval, lock=False)
        self.lock = multiprocessing.Lock()

        self.minval = minval
        self.maxval = maxval

        # Set (per process) once an acquisition timed out: the lock is likely
        # orphaned by a dead process and will never be released, so later
        # operations use a much shorter timeout and stop repeating the warning
        # - otherwise every counter op in every process pays the full timeout
        # plus a console line, forever (review finding)
        self._lock_broken = False


    def _acquireLock(self):
        """ Acquire the lock with a timeout. Returns True if the lock was actually acquired. """

        timeout = 0.5 if self._lock_broken else SAFE_VALUE_LOCK_TIMEOUT
        acquired = self.lock.acquire(timeout=timeout)

        if not acquired and not self._lock_broken:
            self._lock_broken = True
            log.warning('SafeValue: lock not acquired after {:.0f} s - a process likely died while '
                        'holding it. Proceeding without the lock (later operations retry with a '
                        'short timeout, without repeating this warning).'.format(
                            SAFE_VALUE_LOCK_TIMEOUT))

        if acquired and self._lock_broken:
            self._lock_broken = False

        return acquired


    def increment(self):
        acquired = self._acquireLock()
        try:
            self.val.value += 1

            if self.maxval is not None:
                if self.val.value > self.maxval:
                    self.val.value = self.maxval
        finally:
            if acquired:
                self.lock.release()


    def decrement(self):
        acquired = self._acquireLock()
        try:
            self.val.value -= 1

            if self.minval is not None:
                if self.val.value < self.minval:
                    self.val.value = self.minval
        finally:
            if acquired:
                self.lock.release()


    def set(self, n):
        acquired = self._acquireLock()
        try:
            self.val.value = n
        finally:
            if acquired:
                self.lock.release()


    def value(self):
        acquired = self._acquireLock()
        try:
            return self.val.value
        finally:
            if acquired:
                self.lock.release()



class BackupContainer(object):
    def __init__(self, inputs, outputs):
        """ Container for storing the inputs and outputs of a certain worker function. This container is 
            saved to disk when the worker function finishes, and can be later restored. 
        """

        self.inputs = inputs
        self.outputs = outputs



class QueuedPool(object):
    def __init__(self, func, cores=None, log=None, delay_start=0, worker_timeout=2000, backup_dir='.', \
        input_queue_maxsize=None, low_priority=False, func_extra_args=None, func_kwargs=None, 
        worker_wait_inbetween_jobs=0.1, print_state=True, config=None, backup_tag=None):
        """ Provides capability of creating a pool of workers which will process jobs in a given queue, and 
        the input queue can be updated in another thread. 

        The workers will process the queue until the pool is deliberately closed. All results are stored in an 
        output queue. It is also possible to change the number of workers in a pool during runtime.

        The default worker timeout time is 2000 seconds.

        Arguments:
            func: [function] Worker function to which the arguments from the queue will be passed

        Keyword arguments:
            cores: [int] Number of CPU cores to use. None by default. If negative, then the number of cores 
                to be used will be the total number available, minus the given number.
            log: [logging handle] A logger object which will be used for logging.
            delay_start: [float] Number of seconds to wait after init before the workers start working. It can
                be shortened later, see limitStartDelay.
            worker_timeout: [int] Number of seconds to wait before the queue is killed due to a worker getting 
                stuck.
            backup_dir: [str] Path to the directory where result backups will be held.
            input_queue_maxsize: [int] Maximum size of the input queue. Used to conserve memory. Can be set
                to the number of cores, optimally. None by default, meaning there is no size limit.
            low_priority: [bool] If True, the child processes will run with a lower priority, i.e. larger
                'niceness' (available only on Unix).
            func_extra_args: [tuple] Extra arguments for the worker function. Can be used when there
                arguments are the same for all function calls to conserve memory if they are large. None by
                default.
            func_kwargs: [dict] Extra keyword arguments for the worker function. Can be used when there
                arguments are the same for all function calls to conserve memory if they are large. None by
                default.
            worker_wait_inbetween_jobs: [float] Wait this number of seconds after finished a job and putting
                the result in the output queue. 0.1 s by default.
            print_state: [bool] Print state of workers during execution, True by default.
            config: [Config] Configuration for the log filter of the workers. None by default.
            backup_tag: [str] What the results depend on besides the job itself, e.g. a fingerprint of the settings.
                Results backed up with another tag are not used. None by default.
        """


        # If the cores are not given, use all available cores
        if cores is None:
            cores = multiprocessing.cpu_count()


        # If cores are negative, use the total available cores minus the given number
        if cores <= 0:

            cores = multiprocessing.cpu_count() + cores

            if cores < 1:
                cores = 1

            if cores > multiprocessing.cpu_count():
                cores = multiprocessing.cpu_count()


        if func_extra_args is None:
            func_extra_args = ()

        if func_kwargs is None:
            func_kwargs = {}


        self.cores = SafeValue(cores, minval=1, maxval=multiprocessing.cpu_count())
        self.log = log

        # Grab the logging queue on the parent side so each worker can re-attach logging
        # under the 'forkserver'/'spawn' start methods (handlers are not inherited there)
        self.logging_queue = getLoggingQueue()

        self.start_time = time.time()

        # Start delay in whole seconds after start_time. It is shared with the workers, so it can be shortened
        #   while they wait (limitStartDelay). Lock-free, as the workers may be killed at any time
        self.delay_start = multiprocessing.Value('i', int(math.ceil(delay_start)), lock=False)

        self.worker_timeout = worker_timeout
        self.low_priority = low_priority
        self.func_extra_args = func_extra_args
        self.func_kwargs = func_kwargs
        self.worker_wait_inbetween_jobs = worker_wait_inbetween_jobs

        # Initialize queues (for some reason queues from Manager need to be created, otherwise they are
        # blocking when using get_nowait)
        self.manager = multiprocessing.Manager()

        # Only init with maxsize if given, otherwise it return a TypeError when fed data from Compressor
        if input_queue_maxsize is None:
            self.input_queue = self.manager.Queue()
        else:
            self.input_queue = self.manager.Queue(maxsize=input_queue_maxsize)

        self.output_queue = self.manager.Queue()

        self.func = func
        self.config = config
        self.pool = None

        self.total_jobs = SafeValue(minval=0)

        # Number of jobs the workers took from the input queue, in the order in which they were added
        self.started_jobs = SafeValue(minval=0)

        self.active_workers = SafeValue(minval=0, maxval=multiprocessing.cpu_count())
        self.available_workers = SafeValue(self.cores.value(), minval=0, maxval=multiprocessing.cpu_count())
        # Lock-free flag: workers are OOM-killable and terminated when stuck, and a killed
        # worker must not be able to orphan an Event lock (see AtomicFlag)
        self.kill_workers = AtomicFlag()


        ### Backing up results

        self.bkup_dir = backup_dir
        self.bkup_tag = backup_tag
        self.bkup_file_prefix = 'rms_queue_bkup_{:s}_'.format(getattr(func, '__name__', 'job'))
        self.bkup_file_extension = '.pickle'

        # The backed up results of a previous run stay on the disk, and a worker reads one only when its job comes
        #   up. All results of a long night would fill the memory of a small computer
        if self.bkup_dir is not None:
            self.printAndLog("Found {:d} backed up results...".format(len(self._listBackupFiles())))

        ### ###

        self.print_state = print_state


    def __getstate__(self):
        """ Return a picklable representation of the pool.

        Required under the 'spawn' (Windows/macOS default) and 'forkserver' (Linux default
        from Python 3.14) start methods, where the Pool initializer (the bound method
        self._workerFunc) is pickled and sent to each worker process. The SyncManager
        (self.manager) and the Pool handle (self.pool) are neither picklable nor needed in
        workers; the Manager queue/value proxies ARE picklable and transparently reconnect
        on the worker side. Everything else (SafeValue Value/Lock counters, the kill Event)
        reduces correctly during a real spawn and is needed by the workers.
        A logging.Logger is not picklable before Python 3.7, so it is reduced to its name
        and re-fetched in the worker (handlers are not inherited across processes anyway).

        Under 'fork' no pickling occurs, so this method is never called and behavior is
        unchanged.
        """
        state = self.__dict__.copy()
        state['manager'] = None
        state['pool'] = None
        state['log'] = self.log.name if self.log is not None else None
        return state


    def __setstate__(self, state):
        """ Restore state in a worker process, re-fetching the logger by name. manager/pool
            stay None in the child; the worker reconnects to the parent's manager server
            through the pickled Queue proxies. """
        log_name = state.get('log')
        self.__dict__.update(state)
        self.log = getLogger(log_name) if log_name is not None else None


    def printAndLog(self, *args):
        """ Print and log the given message. """

        message = " ".join(list(map(str, args)))
        print(message)

        if self.log is not None:
            self.log.info(message)


    def _backupFileName(self, inputs):
        """ Get the name of the backup file of a job. It has a fingerprint of the job and of the backup tag, so the
            result of a job is found without reading any other backup.

        Arguments:
            inputs: [list] Arguments of the worker function, as given to addJob.

        Return:
            [str] Name of the backup file.
        """

        fingerprint = hashlib.sha256()

        # Every argument is pickled on its own, as the pickle of a whole list also depends on which of its elements
        #   are the same object
        for value in [self.bkup_tag] + list(inputs):

            # The path of the backup directory may be written in another way in the next run
            if isinstance(value, str) and (value == self.bkup_dir):
                continue

            fingerprint.update(pickle.dumps(value, protocol=2))

        return self.bkup_file_prefix + fingerprint.hexdigest()[:16] + self.bkup_file_extension


    def saveBackupFile(self, inputs, outputs):
        """ Save the pair of inputs and outputs to disk, so if the script breaks, previous results can be
            loaded in and processing can continue from that point.

        A result which can't be saved (e.g. on a full disk) only has to be computed again in such a case, so this
        never raises an error.

        Arguments:
            inputs: [list] Arguments of the worker function, as given to addJob.
            outputs: [object] What the worker function returned.
        """

        if self.bkup_dir is None:
            return

        try:

            # Write the file under another name first, so nobody ever reads a half-written backup. Every worker has
            #   its own such file
            tmp_file_name = '{:s}{:d}.tmp'.format(self.bkup_file_prefix, os.getpid())
            savePickle(BackupContainer(inputs, outputs), self.bkup_dir, tmp_file_name)

            os.replace(os.path.join(self.bkup_dir, tmp_file_name),
                os.path.join(self.bkup_dir, self._backupFileName(inputs)))

        except Exception as e:
            self.printAndLog('Failed saving the backup of a result:', repr(e))


    def loadBackupFile(self, inputs):
        """ Load the result of a job which was backed up by a previous run.

        Arguments:
            inputs: [list] Arguments of the worker function, as given to addJob.

        Return:
            [object] What the worker function returned, None if there is no backup or it can't be read.
        """

        if self.bkup_dir is None:
            return None

        try:
            file_name = self._backupFileName(inputs)

            if not os.path.isfile(os.path.join(self.bkup_dir, file_name)):
                return None

            bkup_obj = loadPickle(self.bkup_dir, file_name)

            # A damaged file gives None
            return bkup_obj.outputs if (bkup_obj is not None) else None

        except Exception as e:
            self.printAndLog('Failed loading the backup of a result:', repr(e))
            return None


    def _listBackupFiles(self, leftovers=False):
        """ List the backup files of the worker function in the backup directory. The backups of other functions are
            left out, e.g. those of the running detection if the stars are extracted in the same directory.

        Keyword arguments:
            leftovers: [bool] Also list the files which were not finished and those of older RMS versions, which are
                not used any more. False by default.

        Return:
            [list] Names of the files.
        """

        patterns = [re.escape(self.bkup_file_prefix) + r'[0-9a-f]{16}\.pickle']

        # The unfinished files have the number of the worker, the older versions had a counter and random characters
        if leftovers:
            patterns += [re.escape(self.bkup_file_prefix) + r'[0-9]+\.tmp', r'rms_queue_bkup_[0-9]+_[0-9a-z]+\.pickle']

        return [file_name for file_name in os.listdir(self.bkup_dir)
            if any(re.fullmatch(pattern, file_name) for pattern in patterns)]


    def deleteBackupFiles(self):
        """ Delete all backup files of the worker function in the backup folder. """

        if self.bkup_dir is not None:

            # Go though all backup files
            for file_name in self._listBackupFiles(leftovers=True):

                # Remove the backup file, another process may have removed it already
                try:
                    os.remove(os.path.join(self.bkup_dir, file_name))
                except FileNotFoundError:
                    pass



    def _workerFunc(self, func):
        """ A wrapper function for the given worker function. Handles the queue operations. """

        # Re-attach logging in this worker process. Under 'forkserver'/'spawn' (the default on
        # Linux from Python 3.14) a worker does not inherit the parent's root logger handlers,
        # so records from the worker function (and printAndLog) would otherwise never reach the
        # listener. Pass the config when the caller provided one so the worker-side
        # InRmsFilter engages: without it every third-party DEBUG record is pickled and
        # pushed across the queue only to be discarded by the listener's filter (review
        # finding - wasted IPC on the smallest boxes). This also sets SIGINT to be ignored
        # so the parent coordinates shutdown.
        initChildProcess(self.logging_queue, self.config)

        # Set lower priority, if given
        if self.low_priority:

            # Try setting the process niceness (available only on Unix systems)
            try:
                os.nice(20)
                self.printAndLog('Set low priority for processing thread!')
            except Exception as e:
                self.printAndLog('Setting niceness failed with message:\n' + repr(e))


        # Wait until the delay has passed, it may be shortened in the meantime
        while self.startDelayLeft() > 0:

            # The pool is being closed or restarted with a different number of workers
            if self.kill_workers.is_set():
                return

            time.sleep(0.1)

        self.active_workers.increment()

        
        input_ret_failures = 0

        while True:

            # Get the function arguments. The get is TIMED so an idle worker
            # wakes periodically and can honor kill_workers - a worker blocked
            # in get() forever never sees the flag, and every graceful
            # shutdown path then degrades to terminate() (review finding).
            try:
                args = self.input_queue.get(True, 5)

            except queue_module.Empty:
                if self.kill_workers.is_set():
                    self.printAndLog('Worker exiting on kill request while idle')
                    break
                continue

            except Exception:
                tb = traceback.format_exc()
                self.printAndLog('Failed retrieving inputs...')
                self.printAndLog(tb)

                # The pool is being closed, e.g. because the process which holds the queue is gone
                if self.kill_workers.is_set():
                    break

                if input_ret_failures > 5:
                    self.printAndLog("Too many failures to get inputs for QueuedPool, assuming all inputs were processed...")
                    break

                input_ret_failures += 1
                time.sleep(1.0)
                continue


            # The 'poison pill' for killing the worker when closing is requested
            if args is None:
                break

            self.available_workers.decrement()
            self.started_jobs.increment()

            # Take the result from the backup if this job was done by a previous run
            result = self.loadBackupFile(args)

            if result is not None:
                self.printAndLog('Result loaded from backup for input: {:s}'.format(str(args)))


            # Process the inputs if they haven't been processed already
            else:

                # Catch errors in workers and handle them softly
                try:

                    # Call the original worker function and collect results
                    all_args = tuple(args) + tuple(self.func_extra_args)
                    result = func(*all_args, **self.func_kwargs)

                except Exception:
                    tb = traceback.format_exc()

                    self.printAndLog(tb)

                    result = None


                # Back up the result to disk before it counts as done, so it can't get lost if the program is ended in
                #   between. A failed job has no backup, so the next run tries it again
                if result is not None:
                    self.saveBackupFile(args, result)


            # Save the results to an output queue. They are pickled, as the process which holds the queue would
            #   otherwise keep them as Python objects, which take several times more memory
            self.output_queue.put(pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL))
            self.available_workers.increment()
            time.sleep(self.worker_wait_inbetween_jobs)

            # Exit if exit is requested
            if self.kill_workers.is_set():
                self.printAndLog('Worker killed!')
                break

        self.active_workers.decrement()



    def startDelayLeft(self):
        """ Get the time left until the workers start working.

        Return:
            [float] Seconds until the end of the start delay, 0 if it has passed.
        """

        return max(0.0, self.start_time + self.delay_start.value - time.time())


    def limitStartDelay(self, max_wait):
        """ Shorten the start delay, so the workers start working at most the given time from now. A delay which
            ends sooner is left as it is.

        Arguments:
            max_wait: [float] Longest time to wait from now (s), 0 to start right away.
        """

        if self.startDelayLeft() > max_wait:
            self.delay_start.value = int(math.ceil(time.time() + max_wait - self.start_time))


    def startPool(self, cores=None):
        """ Start the pool with the given worker function and number of cores. """

        if cores is not None:
            self.cores.set(cores)

        # Get the value once and use it locally
        core_value = self.cores.value()
        if core_value < 1:
            self.printAndLog('WARNING: Core count was {:d}, using minimum of 1'.format(core_value))
            self.cores.set(1)
            num_cores = 1
        else:
            num_cores = core_value

        self.printAndLog('Using {:d} cores'.format(num_cores))

        # Initialize the pool of workers with the given number of worker cores
        # Comma in the argument list is a must!
        self.pool = multiprocessing.Pool(num_cores, self._workerFunc, (self.func, ))



    def _poolWorkers(self):
        """ Return the worker processes of the pool.

        multiprocessing.Pool keeps them in its private attribute _pool, which every supported Python
        version has. Should it ever be missing, an empty list is returned: the workers are then taken as
        gone, and the pool is shut down by the standard terminate() and join() instead of the escalation
        of _shutdownPool.

        Return:
            [list] Worker processes of the pool, empty if there is no pool or they are not available.
        """

        # No pool started
        if self.pool is None:
            return []

        # The private list of the workers, if this Python version has it
        workers = getattr(self.pool, '_pool', None)
        if workers is None:
            return []

        return list(workers)


    def _shutdownPool(self, graceful_timeout=30):
        """ Close the pool, giving the workers time to exit on their own after receiving poison
            pills. terminate() is only used as a last resort: killing a worker that is mid-write
            on a queue it shares with other processes (e.g. the logging queue) can orphan the
            queue's internal lock and permanently wedge every other process using it.

        Keyword arguments:
            graceful_timeout: [float] Seconds to wait for workers to exit before terminating.
        """

        self.printAndLog('Closing pool...')

        # Let idle workers exit via their periodic kill_workers check (the
        # timed input_queue.get); callers that must reuse the pool afterwards
        # (updateCoreNumber) clear the flag themselves
        self.kill_workers.set()

        self.pool.close()

        # Wait for the workers to exit on their own
        t_beg = time.time()
        while any([w.is_alive() for w in self._poolWorkers()]):

            if (time.time() - t_beg) > graceful_timeout:
                self.printAndLog('Workers still alive after {:.0f} s, terminating...'.format(
                    float(graceful_timeout)))
                break

            time.sleep(0.5)

        # pool.terminate() cannot run yet: CPython's _terminate_pool ends with an
        # unbounded join() over every live worker, so a SIGTERM-ignoring worker
        # would hang shutdown inside terminate() before any escalation is reached
        # (review finding). Escalate manually first - SIGTERM, bounded wait,
        # SIGKILL - and only hand the pool to terminate()/join() once every
        # worker is confirmed dead.
        if any([w.is_alive() for w in self._poolWorkers()]):

            for w in self._poolWorkers():
                if w.is_alive():
                    try:
                        w.terminate()
                    except (OSError, AttributeError):
                        pass

            t_beg = time.time()
            while any([w.is_alive() for w in self._poolWorkers()]) \
                    and ((time.time() - t_beg) < 10):
                time.sleep(0.25)

            for w in self._poolWorkers():
                if w.is_alive():
                    self.printAndLog('Worker {} survived terminate(), sending '
                        'SIGKILL...'.format(w.pid))
                    try:
                        if hasattr(signal, 'SIGKILL'):
                            os.kill(w.pid, signal.SIGKILL)
                        else:
                            w.terminate()
                    except (OSError, AttributeError):
                        pass

            # Give SIGKILL a moment to be delivered and the workers reaped
            t_beg = time.time()
            while any([w.is_alive() for w in self._poolWorkers()]) \
                    and ((time.time() - t_beg) < 5):
                time.sleep(0.25)

        if any([w.is_alive() for w in self._poolWorkers()]):
            # A worker stuck in uninterruptible I/O (hung camera/USB) survives even
            # SIGKILL, and terminate()/join() would hang on it forever - abandon the
            # pool instead of wedging shutdown
            self.printAndLog('A worker survived SIGKILL (uninterruptible I/O), '
                'abandoning the pool without joining...')
        else:
            self.pool.terminate()
            self.printAndLog('Joining pool...')
            self.pool.join()

        self.active_workers.set(0)


    def closePool(self):
        """ Wait until all jobs are done and close the pool. If the start delay is not over yet, the jobs are done
            after it. If the waiting fails (e.g. the system ended the process which holds the queues, as there was
            no memory left), the workers are ended before the error is raised.
        """

        try:
            self._finishJobs()

        except Exception:
            self._shutdownPool(graceful_timeout=10)
            raise


    def _finishJobs(self):
        """ Wait until all jobs are done and close the pool (see closePool). """

        if self.pool is not None:

            c = 0

            prev_output_qsize = 0
            output_qsize_last_change = time.time()
            all_workers_idle_time = None

            # Wait until the input queue is empty, then close the pool
            while True:

                c += 1

                if c%500 == 0 and self.print_state:
                    self.printAndLog('-----')
                    self.printAndLog('Cores in use:', self.cores.value())
                    self.printAndLog('Active worker threads:', self.active_workers.value())
                    self.printAndLog('Idle worker threads:', self.available_workers.value())
                    self.printAndLog('Total jobs:', self.total_jobs.value())
                    self.printAndLog('Finished jobs:', self.output_queue.qsize())


                # Keep track of the changes of the output queue size
                if self.output_queue.qsize() != prev_output_qsize:
                    prev_output_qsize = self.output_queue.qsize()
                    output_qsize_last_change = time.time()

                # If the output queue size is zero, meaning no jobs are done, increase the time by the delay
                #   time
                if prev_output_qsize == 0:
                    worker_timeout = self.worker_timeout + self.delay_start.value

                else:
                    worker_timeout = self.worker_timeout

                # If the queue has been idle for too long, kill it
                if (time.time() - output_qsize_last_change) > worker_timeout:
                    self.printAndLog('One of the workers got stuck longer than {:.1f} seconds, killing multiprocessing...'.format(float(worker_timeout)))

                    # Only the stuck worker needs terminate() - the N-1 healthy
                    # ones exit on kill_workers within their 5 s get() timeout,
                    # so they are never killed mid-write on a shared queue
                    # (review finding). _shutdownPool sets the flag, waits, and
                    # escalates for the genuinely stuck one.
                    self._shutdownPool(graceful_timeout=10)

                    break




                # If all workers are idle, set the last idle time. Workers which still wait for the start delay to
                #   pass are not idle, their jobs are yet to be done
                if self.startDelayLeft() > 0:
                    all_workers_idle_time = None

                elif all_workers_idle_time is None:
                    if self.available_workers.value() >= self.cores.value():
                        all_workers_idle_time = time.time()
                        self.printAndLog('All workers are idle!')
                else:
                    
                    # Check if the workers are still idle
                    if self.available_workers.value() < self.cores.value():
                        self.printAndLog('All workers are NOT idle anymore!')
                        all_workers_idle_time = None


                # If all workers have been idle for a while, terminate the queue
                if all_workers_idle_time is not None:
                    if (time.time() - all_workers_idle_time) > IDLE_WORKERS_TIMEOUT:

                        # While there are jobs left, the workers only look idle. On a computer which is out of memory
                        #   it can take them minutes to get the next job. If they never get it, the pool is closed
                        #   after the worker timeout above
                        jobs_left = self.input_queue.qsize()
                        if jobs_left > 0:
                            self.printAndLog('All workers were idle for more than {:d} seconds, but there are still {:d} '
                                'jobs to do, waiting for the workers...'.format(IDLE_WORKERS_TIMEOUT, jobs_left))
                            all_workers_idle_time = time.time()
                            continue

                        self.printAndLog('All workers were idle for more than {:d} seconds, shutting down the '
                            'pool...'.format(IDLE_WORKERS_TIMEOUT))

                        # Wake the idle workers with poison pills so they exit cleanly instead of
                        # being terminated mid-run. Count pills from the real
                        # spawned-worker list: with total_jobs == 0 and
                        # delay_start, active_workers can still be 0 here and
                        # zero pills would silently degrade the shutdown to the
                        # terminate path (review finding).
                        for i in range(max(self.active_workers.value(),
                                len(self._poolWorkers()))):
                            self.input_queue.put(None)

                        self._shutdownPool()

                        break




                
                # If all jobs are done, close the pool
                if self.output_queue.qsize() >= self.total_jobs.value():

                    self.printAndLog('Inserting poison pills...')

                    # Insert the 'poison pill' to the queue, to kill all workers
                    # (counted from the real spawned-worker list - see above)
                    for i in range(max(self.active_workers.value(),
                            len(self._poolWorkers()))):
                        self.printAndLog('Inserting pill', i + 1)
                        self.input_queue.put(None)


                    time.sleep(0.5)


                    # Wait until the poison pills are 'swallowed' (do this until timeout)
                    timeout = 60 # seconds
                    timeout_count = 0
                    while (self.input_queue.qsize() > 0) and (self.active_workers.value() > 0):
                        self.printAndLog('Swallowing pills...', self.input_queue.qsize())
                        time.sleep(1)

                        timeout_count += 1

                        # Wall-clock escape: an OOM-killed worker permanently
                        # skews the counters (its decrement never runs), and
                        # the conditional break below can then never fire -
                        # closePool hung forever before reaching _shutdownPool
                        # (review finding). Bail out unconditionally at
                        # timeout; _shutdownPool bounds everything after.
                        if timeout_count > timeout:
                            if self.available_workers.value() < self.cores.value():
                                self.printAndLog('Pill swallowing timed out with skewed '
                                    'worker counters - proceeding to shutdown anyway')
                            break


                    # Close the pool and let the workers, which have swallowed their poison
                    # pills, exit on their own
                    self._shutdownPool()

                    break

                else:
                    time.sleep(0.1)



    def shutdownManager(self):
        """ Shut down the Manager server process. Call this after all results have been collected. """

        if hasattr(self, 'manager') and self.manager is not None:
            try:
                self.manager.shutdown()
            except Exception:
                pass
            self.manager = None


    def updateCoreNumber(self, cores=None):
        """ Update the number of cores/workers used by the pool.

        Arguments:
            cores: [int] Number of CPU cores to use. None by default.

        """

        # Kill the workers
        self.kill_workers.set()

        # Wait until all workers have exited
        loop_start = time.time()
        while self.active_workers.value() > 0:
            self.printAndLog('Active workers:', self.active_workers.value())
            time.sleep(0.1)

            # Break the loop if waiting for more than 100 s
            if abs(time.time() - loop_start) > 100:
                break

        # Join the previous pool, terminating only if the workers did not exit on their own
        # (_shutdownPool sets kill_workers; cleared below before the new pool starts)
        self._shutdownPool()

        self.kill_workers.clear()

        # If cores were not given, use all available cores
        if cores is None:
            cores = multiprocessing.cpu_count()

        self.printAndLog('Setting new number of cores to:', cores)
        self.cores.set(cores)

        # Init a new pool
        self.printAndLog('Starting new pool...')
        self.startPool()



    def addJob(self, job, wait_time=0.1, repeated=False):
        """ Add a job to the input queue. Job can be a list of arguments for the worker function. If a list is
            not given, the arguments will be wrapped in the list.

        """

        if not isinstance(job, list):
            job = [job]

        # Add a job to the queue
        try:
            
            self.input_queue.put(job)
            time.sleep(wait_time/2.0)

            # Track the total number of jobs received
            self.total_jobs.increment()

        # Sometimes the pipe gets broken, so try handling it gracefully
        except broken_pipe_exception as exc:

            self.printAndLog("Pipe IOError caught, trying to handle it gracefully...")

            if broken_pipe_exception == IOError:
                if exc.errno != EPIPE:
                    raise


            # Try adding the job to processing queue again
            if not repeated:
                time.sleep(0.1)
                self.addJob(job, wait_time=wait_time, repeated=True)
                time.sleep(0.1)
                return None

            else:
                self.printAndLog("Error! Failed adding the job to processing list the second time...")
                raise broken_pipe_exception("Input queue pipe broke!")


        time.sleep(wait_time)


    def allDone(self):
        """ If all jobs are done, return True.
        """

        if self.output_queue.qsize() == self.total_jobs.value():
            return True

        else:
            return False



    def getResults(self):
        """ Get the results from the output queue and store them in a list. The output list will be returned. 
        """

        results = []

        # Get all elements in the output queue. Any other error than its end is raised, so results are never missing
        #   without the caller knowing it
        while True:
            try:
                result = self.output_queue.get_nowait()
            except queue_module.Empty:
                break

            # The workers pickled the results
            results.append(pickle.loads(result))

        return results



def exampleWorker(in_str, in_num):
    """ An example worker function. """

    print('Got:', in_str, in_num)


    # Wait for in_num seconds
    t1 = time.time()
    while True:
        if time.time() - t1 > in_num:
            break


    # Cause an error in the worker when input is 0
    5/in_num


    return in_str + " " + str(in_num) + " X"




if __name__ == "__main__":

    # # Init logging
    # logging.basicConfig()
    # log = getLogger('rmslogger', level="INFO")
     # log = getLogger('rmslogger', level="DEBUG")

    log = None

    # Initialize the pool with only one core, timeout of only 10 seconds
    workpool = QueuedPool(exampleWorker, cores=1, log=log, worker_timeout=10)

    # Give the pool something to do
    for i in range(1, 3):

        workpool.addJob(["hello", i])

        time.sleep(0.1)


    # Start the pool
    workpool.startPool()

    time.sleep(2)

    print('Updating cores...')

    # Use all available cores
    #workpool.updateCoreNumber(3)

    print('Adding more jobs...')

    # Give the pool some more work to do
    for i in range(1, 4):
        workpool.addJob(["test1", i])
        time.sleep(0.05)


    workpool.addJob(["long time", 99])

    print('Closing the pool...')

    # Wait for everything to finish and close the pool
    workpool.closePool()


    # Print out the results
    results = workpool.getResults()

    print(results)

    # Delete all backed up files
    workpool.deleteBackupFiles()