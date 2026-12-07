import os
open('harness.py','w').write(open('/tmp/harness.py').read() if os.path.exists('/tmp/harness.py') else '')
print(os.listdir('.'))
