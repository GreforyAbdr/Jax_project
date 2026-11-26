import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sys, os

_working = '/kaggle/working'
_here = os.path.dirname(os.path.abspath(__file__))

if os.path.isfile(os.path.join(_working, 'main_jax.py')):
    sys.path.insert(0, _working)
else:
    sys.path.insert(0, _here)

from physics.model import main
if __name__ == '__main__':
    main()
