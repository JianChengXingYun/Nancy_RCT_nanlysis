"""Read-only Excel worksheet reader for the archived primary analysis."""
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import re
_NS='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
def excel_index(key):
 s=re.match(r'([A-Z]+)',key).group(1);v=0
 for x in s:v=v*26+ord(x)-64
 return v-1
def sheet_rows(path,sheet='xl/worksheets/sheet2.xml',ncols=180):
 with ZipFile(path) as z:
  root=ET.fromstring(z.read('xl/sharedStrings.xml'))
  strs=[]
  for el in root.findall(_NS+'si'):
   strs.append(''.join(t.text or '' for t in el.iter(_NS+'t')))
  root=ET.fromstring(z.read(sheet))
  sd=root.find(_NS+'sheetData')
  rows=[]
  for row in sd.findall(_NS+'row'):
   line=[None]*ncols
   for c in row.findall(_NS+'c'):
    col=excel_index(c.attrib['r'])
    if col>=ncols:continue
    v=c.find(_NS+'v');t=c.get('t','n')
    if t=='inlineStr':
     val=''.join(el.text or '' for el in c.iter(_NS+'t'))
    elif v is None:val=None
    elif t=='s':val=strs[int(v.text)]
    elif t in ('str','e'):val=v.text
    elif t=='b':val=bool(int(v.text))
    else:
     try:val=float(v.text)
     except:val=v.text
    line[col]=val
   rows.append(line)
 return rows
