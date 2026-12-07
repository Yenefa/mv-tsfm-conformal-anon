import os
for base in ['/inputs', '.', '/', os.getcwd()]:
    try:
        print('===', base, '->', os.path.abspath(base))
        print(sorted(os.listdir(base))[:80])
    except Exception as e:
        print('ERR', base, e)
