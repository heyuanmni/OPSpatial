"""Run the vNext test suite without requiring pytest."""
import sys, os, traceback, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tests'))
import test_vnext as T

def main():
    names = [n for n in dir(T) if n.startswith('test_')]
    if len(sys.argv) > 1:
        names = [n for n in names if sys.argv[1] in n]
    npass = nskip = nfail = 0
    t0 = time.time()
    for n in sorted(names):
        try:
            r = getattr(T, n)()
            if isinstance(r, str) and r.startswith('skipped'):
                print(f'  SKIP  {n}  ({r})'); nskip += 1
            else:
                print(f'  ok    {n}'); npass += 1
        except Exception:
            print(f'  FAIL  {n}'); traceback.print_exc(); nfail += 1
    print(f'\n{npass} passed, {nskip} skipped, {nfail} failed  [{time.time()-t0:.1f}s]')
    return 1 if nfail else 0

if __name__ == '__main__':
    sys.exit(main())
