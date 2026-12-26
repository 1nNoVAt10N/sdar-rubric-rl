"""Only R004 D01 is scored here. All decisions come from a CPU child."""
import atexit
import json
import os
from pathlib import Path
import select
import subprocess
import threading

ENGINE = os.environ.get("MATH_VERIFY_PYTHON")
if not ENGINE or not Path(ENGINE).is_absolute() or not os.access(ENGINE, os.X_OK):
    raise RuntimeError("Set MATH_VERIFY_PYTHON to the absolute path of the isolated grader Python")
SCRIPT = Path(__file__).with_name('math_verifier.py').resolve()
_worker = None
_lock = threading.Lock()

@atexit.register
def close_worker():
    global _worker
    w, _worker = _worker, None
    if w:
        if w.poll() is None:
            w.terminate()
        try:
            w.wait(timeout=3)
        except subprocess.TimeoutExpired:
            w.kill()
            w.wait()
        w.stdin.close()
        w.stdout.close()

def receive(timeout):
    if not select.select([_worker.stdout], [], [], timeout)[0]:
        raise TimeoutError('Math-Verify worker timed out')
    line = _worker.stdout.readline()
    if not line:
        raise BrokenPipeError('Math-Verify worker exited')
    return line.strip()

def start_worker():
    global _worker
    if _worker is not None and _worker.poll() is None:
        return
    close_worker()
    # Start outside Ray's Python path and GPU runtime, in the frozen grader venv.
    env = dict(PATH='/usr/bin:/bin', LANG='C.UTF-8', CUDA_VISIBLE_DEVICES='',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    _worker = subprocess.Popen([ENGINE,'-IBu',str(SCRIPT)], env=env, stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, text=True, bufsize=1)
    try:
        if receive(180) != 'math-verify 0.9.0 ready':
            raise RuntimeError('Math-Verify failed self-check')
    except Exception:
        close_worker()
        raise
    print(f'Independent CPU Math-Verify 0.9.0 ready pid={_worker.pid}', flush=True)

def check(response, gold):
    with _lock:
        for attempt in range(2):
            try:
                start_worker()
                _worker.stdin.write(json.dumps([response,gold])+'\n')
                _worker.stdin.flush()
                result = json.loads(receive(12))
                if result.get('verdict') not in {'yes','no','unparsed','timeout','no_final','ambiguous'}:
                    raise RuntimeError('Invalid verifier verdict')
                if result['verdict'] == 'timeout' and not attempt:
                    continue
                return result
            except (BrokenPipeError,TimeoutError):
                close_worker()
                if attempt:
                    raise RuntimeError('Independent verifier unavailable after retry')
