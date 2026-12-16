from pathlib import Path
import sys
mode=sys.argv[1]
s=Path('collect3.py').read_text().split('exec(s)')[0]
exec(s)
if mode=='retry':
 s=s.replace('b3/','b3retry/').replace('board3','recheck3').replace('recheck3.sh','recheck3.py').replace("'collect3.py'","'final3.py'")
else:
 assert mode=='span'
 s=s.replace('b3/','b3span/').replace('board3','b3span').replace("tag='lean'","tag='span'").replace("b3span/lean","b3span/span")
 s=s.replace("'collect3.py'","'final3.py','short3.py','span-build.log','span-build.exit','model-span.log','model-span.exit','modelspan.sh'")
 s=s.replace("for f in ['measure.sh'","add('model.json',R/'span-b3-model-check.json')\nfor f in ['measure.sh'")
exec(s)
