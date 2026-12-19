from pathlib import Path
import sys
exec(Path('collect3.py').read_text().split('exec(s)')[0])
s=s.replace('b3/','holdcheck/').replace('board3','holdcheck3').replace('holdcheck3.sh','holdcheck3.py').replace("tag='lean'","tag='span'").replace("holdcheck/lean","holdcheck/span").replace('collect3.py','collecthold.py')
exec(s)
