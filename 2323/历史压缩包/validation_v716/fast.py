import sys,pathlib,json,statistics as s
B=pathlib.Path('/workspace/ctd_v714_hw/work/final')
t=sys.argv[1]; c=pathlib.Path('work')/t
def med(folder,tags):
 d=[json.loads((folder/(x+'.json')).read_text()) for x in tags if (folder/(x+'.json')).exists()]
 return {k:s.median([v for a in d for v in a[k]['samples_us']]) for k in d[0]}
base=med(B,['v716'+t+'a','v716'+t+'b'])
cand=med(c,['a','b'])
groups={}
for l in open('hits'):
 k,n=l.split();groups.setdefault(k,[]).append(n)
for k,names in list(groups.items())+[('all',list(base))]:
 print(k,len(names),round(s.geometric_mean(base[n]/cand[n] for n in names),4),sum(cand[n]>base[n]*1.1 for n in names))
 if k!='all':
  v=sorted(names,key=lambda n:base[n]/cand[n])
  for n in (v[:2]+v[-2:]):print(' ',n,round(base[n],2),round(cand[n],2))
