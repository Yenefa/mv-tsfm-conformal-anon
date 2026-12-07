import os
print('cwd', os.getcwd())
print('size', os.path.getsize('harness.py'))
print(open('harness.py').read()[:200])
