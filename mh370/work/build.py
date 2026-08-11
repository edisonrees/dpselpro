import json
m=open('map.svg').read(); b=open('bathy.svg').read()
D=json.load(open('mapdata.json'))
HTML = open('report_body.html').read()
HTML = HTML.replace('<!--MAP-->', m).replace('<!--BATHY-->', b)
open('/home/user/dpselpro/mh370/mh370-report.html','w').write(HTML)
print('built', len(HTML), 'bytes')
