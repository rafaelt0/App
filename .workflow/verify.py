import json,os,subprocess,sys,pathlib
data=json.load(open('.workflow/members.json'))
directory=pathlib.Path('/tmp/b3lab-verify/evidence')/os.environ['B3LAB_VERIFY_RUN']/'fundamentos'
directory.mkdir(exist_ok=True,parents=True)
def drive(*args):
 return subprocess.check_output(['scripts/verify/b3lab-verify','browser',*args],text=True).strip()
def snap(key):
 base=directory/('home-class-'+key)
 drive('snapshot',str(base)+'.aria.txt')
 drive('screenshot',str(base)+'.png','--full')
def state():
 return json.loads(drive('eval','''(() => {
 const root=document.querySelector('.pane-sectors'), one=s=>root.querySelector(s), all=s=>Array.from(root.querySelectorAll(s));
 const labels=all('.hm-block b, .sector-stock b');
 return {cls:one('[aria-label=Classe]').value,only:one('[aria-label=Setor]').value,size:one('[aria-label=Tamanho]').value,
 names:all('[aria-label=Setor] option').slice(1).map(o=>o.value),meta:one('.pane-meta').textContent,
 codes:labels.map(el=>el.innerText), clipped:labels.filter(el=>{const a=el.getBoundingClientRect(), b=el.closest('button').getBoundingClientRect();return a.left<b.left-1 || a.right>b.right+1 || el.scrollWidth>el.clientWidth+1 || !a.width}).map(el=>el.innerText),
 blocks:all('.hm-block').length,rows:all('.sector-stock').length,selected:all('[aria-pressed=true].sector-stock,.hm-block.is-selected').length,
 footer:one('.pane-foot')?.textContent, overflow:root.scrollWidth>root.clientWidth+1 || root.getBoundingClientRect().right>innerWidth+1
 }
})()'''))
def check(cls,sector,size,tag):
 s=state()
 expected=data[cls][sector]
 print(tag,cls,sector,s['meta'],s['size'],'blocos',s['blocks'],'lista',s['rows'],'visíveis',len(s['codes']),s['footer'][:65],flush=True)
 assert s['only']==sector and s['cls']==cls and s['size']==size,s
 assert sorted(s['codes'])==sorted(expected) and not s['clipped'],s
 assert s['meta'].startswith(str(len(expected))+' ') and '· 1 setor' in s['meta'],s
 assert not s['selected'] and not s['overflow'],s
 snap(tag)
def select(label,value):
 print(drive('select',label,value),flush=True)
def overview(cls,size='liquidity'):
 s=state()
 assert sorted(s['names'])==sorted(data[cls]),s
 assert not s['only'] and s['size']==size and s['cls']==cls,s
 print('overview',cls,len(s['names']),s['meta'],flush=True)
def run():
 for cls in ['acao_br','fii','acao_us','reit','titulo','etf','outros']:
  if state()['cls']!=cls: select('Classe',cls)
  overview(cls)
  snap(cls+'-overview')
  sector=max(data[cls],key=lambda k:len(data[cls][k]))
  select('Setor',sector)
  check(cls,sector,'equal',cls+'-detail')
  if cls=='acao_br':
   select('Tamanho','liquidity')
   check(cls,sector,'liquidity','b3-liquidity')
   select('Setor','Telecomunicações')
   check(cls,'Telecomunicações','equal','b3-telecom')
   select('Setor','Todos os setores')
   overview(cls)
   snap('b3-clear')
   print(drive('click','Filtrar o mapa por Energia Elétrica'))
   check(cls,sector,'equal','b3-heading')
 select('Setor','Moedas e Câmbio')
 check('outros','Moedas e Câmbio','equal','fx-equal')
 select('Tamanho','liquidity')
 check('outros','Moedas e Câmbio','liquidity','fx-liquidity')
if __name__=='__main__': run()
