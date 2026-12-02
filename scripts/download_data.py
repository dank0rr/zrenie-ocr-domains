"""Download only the 240 manifest images from pinned sources. No full archives."""
from pathlib import Path
import argparse,io,json,urllib.request,urllib.parse,zipfile,time,hashlib
from common import ROOT,read_rows,safe_path,sha256

REPOS={'YAT19':'konstantinkozhin/YAT-19','Peter':'ai-forever/Peter','School':'ai-forever/school_notebooks_RU','OldPrint':'nevmenandr/russian-old-orthography-ocr'}
ARCHIVES={'YAT19':'Images/images 0.zip','Peter':'images.zip','School':'images.zip'}

def request(url,headers=None):
    for attempt in range(3):
        try:return urllib.request.urlopen(urllib.request.Request(url,headers=headers or {}),timeout=90)
        except (OSError,TimeoutError):
            if attempt==2:raise
            time.sleep(1+attempt)

class RangeReader(io.RawIOBase):
    """Seekable HTTP ZIP reader; refuse servers that ignore byte ranges."""
    def __init__(self,url):
        self.url=url;self.pos=0;self.start=0;self.cache=b''
        with request(url,{'Range':'bytes=0-0','Accept-Encoding':'identity'}) as r:
            if r.status!=206:raise RuntimeError('HTTP range unsupported; download the archive manually and use --archives-dir')
            self.size=int(r.headers['Content-Range'].split('/')[-1]);r.read()
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
        if self.pos<0:raise ValueError('Negative seek')
        return self.pos
    def read(self,n=-1):
        n=self.size-self.pos if n<0 else min(n,self.size-self.pos)
        if n<=0:return b''
        if not(self.start<=self.pos and self.pos+n<=self.start+len(self.cache)):
            end=min(self.size-1,self.pos+max(n,262144)-1)
            sep='&' if '?' in self.url else '?'
            with request(self.url+sep+'download=true&range_start='+str(self.pos),{'Range':f'bytes={self.pos}-{end}','Accept-Encoding':'identity'}) as r:
                if r.status!=206 or r.headers.get('Content-Range')!=f'bytes {self.pos}-{end}/{self.size}':raise RuntimeError('Server returned invalid byte range')
                self.cache=r.read()
            if len(self.cache)!=end-self.pos+1:raise RuntimeError('Incomplete HTTP range')
            self.start=self.pos
        start=self.pos-self.start;out=self.cache[start:start+n];self.pos+=len(out);return out

def resolve(domain,member,lock):
    return 'https://huggingface.co/datasets/'+REPOS[domain]+'/resolve/'+lock[domain]+'/'+urllib.parse.quote(member)

def store_image(path,raw,expected_hash):
    if hashlib.sha256(raw).hexdigest()!=expected_hash:raise ValueError('Source image SHA256 mismatch: '+str(path))
    from PIL import Image
    with Image.open(io.BytesIO(raw)) as im:im.verify()
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.part');temp.write_bytes(raw);temp.replace(path)

def download(manifest,lock_path,output,archives_dir=None):
    rows=read_rows(manifest);lock=json.loads(Path(lock_path).read_text())
    for domain in REPOS:
        pending=[r for r in rows if r['domain']==domain and not(safe_path(output,r['path']).is_file() and sha256(safe_path(output,r['path']))==r['sha256'])]
        if not pending:continue
        if domain in ARCHIVES:
            source=(Path(archives_dir)/(domain+'.zip')) if archives_dir else RangeReader(resolve(domain,ARCHIVES[domain],lock))
            try:
                with zipfile.ZipFile(source) as archive:
                    for i,row in enumerate(pending,1):
                        store_image(safe_path(output,row['path']),archive.read(row['source_member']),row['sha256'])
                        print(f'{domain}: {i}/{len(pending)}',flush=True)
            finally:
                if isinstance(source,RangeReader):source.close()
        else:
            for i,row in enumerate(pending,1):
                with request(resolve(domain,row['source_member'],lock)) as r:raw=r.read()
                store_image(safe_path(output,row['path']),raw,row['sha256']);print(f'{domain}: {i}/{len(pending)}',flush=True)
    return len(rows)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest',type=Path,default=ROOT/'data/pages.csv')
    ap.add_argument('--lock',type=Path,default=ROOT/'data/sources.lock.json')
    ap.add_argument('--output',type=Path,default=ROOT/'data/raw')
    ap.add_argument('--archives-dir',type=Path,help='Folder with YAT19.zip, Peter.zip, School.zip; OldPrint still downloads individual pages')
    a=ap.parse_args();print('Verified images:',download(a.manifest,a.lock,a.output,a.archives_dir))
if __name__=='__main__':main()
