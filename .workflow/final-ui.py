from verify import *
def width():
 widths=json.loads(drive('eval','''(() => {const e=document.querySelector(".pane-sectors .pane-meta");return [innerWidth,e.innerText,e.clientWidth,e.scrollWidth]})()'''))
 print("header",widths,flush=True)
 assert widths[2]>=widths[3]
for cls in ['fii','acao_us','reit','titulo','etf','outros','acao_br']:
 sector=max(data[cls],key=lambda k:len(data[cls][k]))
 if cls!='fii':
  select('Classe',cls)
  overview(cls,'equal')
  select('Setor',sector)
 check(cls,sector,'equal','mobile-final-'+cls)
 width()
select('Setor','Telecomunicações')
check('acao_br','Telecomunicações','equal','mobile-final-telecom')
width()
select('Tamanho','liquidity')
check('acao_br','Telecomunicações','liquidity','mobile-final-telecom-liquidity')
select('Setor','Todos os setores')
overview('acao_br','equal')
print(drive('viewport','1440','1000'))
select('Setor','Energia Elétrica')
check('acao_br','Energia Elétrica','equal','desktop-final-energy')
width()
