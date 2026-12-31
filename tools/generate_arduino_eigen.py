#!/usr/bin/env python3
"""Generate a source-only Arduino Eigen provider from one pinned upstream tree.
Default is local read-only verification; download only with explicit --fetch-official.
No compiler, install, upload, publication, source-tree write or duplicate raw extraction.
"""
from pathlib import Path, PurePosixPath
import argparse,hashlib,io,json,os,re,tarfile,urllib.request,urllib.parse,zipfile
HERE=Path(__file__).resolve().parents[1]; DATA=HERE/'arduino/eigen'; LOCK=DATA/'provider.lock.json'; ROOT='ControlLibraryEigen'; H=lambda b:hashlib.sha256(b).hexdigest(); L=lambda b:b.replace(b'\r\n',b'\n'); MAX_ARCHIVE_BYTES=64*1024*1024; MAX_EXPANDED_BYTES=256*1024*1024; MAX_ARCHIVE_MEMBERS=100000

def require(p,msg):
 if not p:raise ValueError(msg)

def safe(n):
 p=PurePosixPath(n);require(p.parts and n==p.as_posix()and not p.is_absolute()and '..'not in p.parts and '\\'not in n and ':'not in n,'unsafe relative path: '+n);return p

def checked_file(root,n,h):
 safe(n);require(re.fullmatch('[0-9a-f]{64}',h) is not None,'invalid pin: '+n);f=root/n
 require(f.is_file()and root.resolve()in f.resolve().parents,'missing or escaped file: '+n);b=f.read_bytes();require(H(b)==h,'SHA256 mismatch: '+n);return b

def read_local(root,pins):
 root=root.resolve();require(root.is_dir(),'Eigen include root not found')
 actual={f.relative_to(root).as_posix()for sub in ('Eigen','unsupported/Eigen')for f in(root/sub).rglob('*')if f.is_file()};actual.add('signature_of_eigen3_matrix_library')
 require(actual==set(pins),'local installed include inventory differs from lock (use exact upstream archive or pinned include tree)')
 return {n:checked_file(root,n,h)for n,h in pins.items()}

def read_archive_bytes(data,lock):
 require(len(data)<=MAX_ARCHIVE_BYTES,'invalid archive size');pins=lock['upstream']['header_sha256'];lic={n:r['sha256']for n,r in lock['licenses'].items()};wanted={**pins,**lic};found={};common=None
 with tarfile.open(fileobj=io.BytesIO(data),mode='r:*')as tar:
  total=0;members=0
  for member in tar:
   members+=1;require(member.size>=0,'negative archive member size');total+=member.size;require(members<=MAX_ARCHIVE_MEMBERS and total<=MAX_EXPANDED_BYTES,'expanded archive budget exceeded')
   name=member.name;pp=PurePosixPath(name);require(not pp.is_absolute()and '..'not in pp.parts and '\\'not in name and ':'not in name,'unsafe archive member: '+name)
   # GitLab archive root spelling can differ between a tag and a commit. Exact
   # member SHA pins, one consistent safe root, and the explicit official URL
   # establish identity; never assume a guessed archive folder spelling.
   if len(pp.parts)<2:continue
   n=PurePosixPath(*pp.parts[1:]).as_posix()
   if n not in wanted:continue
   prefix=pp.parts[0];require(prefix.startswith('eigen-'),'unexpected archive root: '+prefix)
   if common is None:common=prefix
   require(common==prefix and n not in found and member.isfile()and not member.issym()and not member.islnk()and member.size<=4*1024*1024,'unsafe/duplicate expected archive member: '+n)
   stream=tar.extractfile(member);require(stream is not None,'unreadable expected archive member: '+n);b=stream.read(member.size+1);require(len(b)==member.size and H(b)==wanted[n],'official archive member mismatch: '+n);found[n]=b
 require(set(found)==set(wanted),'official archive missing pinned upstream headers or licenses');return {n:found[n]for n in pins}

def read_archive_path(path,lock):
 require(path.is_file()and path.stat().st_size<=MAX_ARCHIVE_BYTES,'invalid archive size');data=path.read_bytes();return read_archive_bytes(data,lock),H(data)

def fetch_official(lock,out):
 require(not out.exists()and out.parent.is_dir(),'download cache must be a new file in an existing directory');url=lock['upstream']['archive_url'];expected='https://gitlab.com/libeigen/eigen/-/archive/'+lock['upstream']['revision']+'/eigen-'+lock['upstream']['revision']+'.tar.gz';require(url==expected,'unexpected upstream URL')
 class OfficialRedirect(urllib.request.HTTPRedirectHandler):
  def redirect_request(self,req,fp,code,msg,headers,newurl):
   dest=urllib.parse.urlparse(newurl);require(dest.scheme=='https'and dest.netloc=='gitlab.com','refusing unapproved redirect before contacting destination')
   return super().redirect_request(req,fp,code,msg,headers,newurl)
 opener=urllib.request.build_opener(OfficialRedirect());req=urllib.request.Request(url,headers={'User-Agent':'ControlLibrary-Arduino-provider-generator/1'})
 with opener.open(req,timeout=60)as resp:
  final=urllib.parse.urlparse(resp.geturl());require(final.scheme=='https'and final.netloc=='gitlab.com','refusing unapproved download redirect');data=resp.read(MAX_ARCHIVE_BYTES+1);require(len(data)<=MAX_ARCHIVE_BYTES,'archive size limit exceeded')
 # Verify every pinned archive member and original license before writing a
 # new cache file. No extraction to disk and no write through canonical source.
 raw=read_archive_bytes(data,lock);out.open('xb').write(data);return raw,H(data)

def overlay(patch,raw):
 sections={};cur=None;hunks=[];hdr=re.compile(br'^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@')
 for line in L(patch).splitlines(keepends=True):
  if line.startswith(b'diff --git '):cur=line.split()[2].decode().removeprefix('a/');safe(cur);require(cur in raw and cur not in sections,'unexpected or duplicate overlay path');sections[cur]=[];hunks=sections[cur]
  elif hdr.match(line):a,b,c,d=hdr.match(line).groups();hunks.append([int(a),int(b or b'1'),int(c),int(d or b'1'),[]])
  elif line[:1]in(b' ',b'+',b'-')and not line.startswith((b'+++ ',b'--- ')):require(cur is not None and hunks,'malformed overlay');hunks[-1][-1].append(line)
 changed={}
 for n,hunks in sections.items():
  old=L(raw[n]).splitlines(keepends=True);result=[];cursor=0
  for a,b,c,d,ls in hunks:
   start=a-1;require(start>=cursor,'overlapping overlay hunks');result+=old[cursor:start];cursor=start;used=0;added=0
   for line in ls:
    tag=line[:1];body=line[1:]
    if tag in (b' ',b'-'):require(cursor<len(old)and old[cursor]==body,'overlay context mismatch: '+n);cursor+=1;used+=1
    if tag in (b' ',b'+'):result.append(body);added+=1
   require(used==b and added==d,'overlay hunk count mismatch: '+n)
  result+=old[cursor:];changed[n]=b''.join(result)
 return changed

def sparse_plan(raw,changed):
 # Pure plan: untouched directory subtrees can be exact read-only junctions for local
 # native smoke. Mixed ancestor directories copy only ordinary sibling files + patches.
 # No junction/symlink creation here; future native runner verifies every target.
 ancestors={str(p)for n in changed for p in PurePosixPath(n).parents if str(p)!='.'};junctions=set();copies=set()
 for n in raw:
  p=PurePosixPath(n);parents=list(reversed(p.parents));parents=[x for x in parents if str(x)!='.' and (str(x)=='Eigen' or str(x).startswith('Eigen/')or str(x)=='unsupported/Eigen'or str(x).startswith('unsupported/Eigen/'))]
  candidate=next((str(x)for x in parents if str(x)not in ancestors),None)
  if candidate is None:copies.add(n)
  else:junctions.add(candidate)
 # No file under a declared junction may be generated or copied.
 require(not any(any(n.startswith(j+'/')for j in junctions)for n in copies),'sparse plan write-through conflict');require(set(changed)<=copies,'overlay outside concrete sparse path')
 return {'junctions_to_exact_original_subtrees':sorted(junctions),'ordinary_files_to_copy':sorted(copies),'patched_files':sorted(changed),'raw_bytes_copied':sum(len(raw[n])for n in copies),'total_upstream_bytes':sum(map(len,raw.values())),'status':'plan only; not materialized, no write-through or cleanup action'}

def assemble(args):
 require(args.fetch_official or args.download_cache is None,'--download-cache is only valid with --fetch-official')
 # Fail obviously invalid output selections before any optional network request.
 if not args.validate_only:
  require(args.out is not None,'--out required unless --validate-only'); early=args.out.resolve();require(early.suffix.lower()=='.zip'and not early.exists()and not early.with_suffix('.receipt.json').exists()and early.parent.is_dir()and not any(x.casefold()=='libraries'for x in early.parts),'output must be a new private ZIP')
 protected={DATA.resolve(),(HERE/'build/performance/dependencies/eigen').resolve()}
 if os.environ.get('CONTROLLIBRARY_EIGEN_ROOT'):protected.add(Path(os.environ['CONTROLLIBRARY_EIGEN_ROOT']).resolve())
 lockbytes=LOCK.read_bytes();lock=json.loads(lockbytes);require(lock['schema']==1 and lock['upstream']['version']=='3.4.1'and len(lock['upstream']['header_sha256'])==lock['upstream']['header_count']==530,'unexpected provider lock')
 if args.expected_lock_sha:require(H(lockbytes)==args.expected_lock_sha,'lock SHA256 mismatch')
 for n,h in lock['canonical_provider_data_sha256'].items():checked_file(DATA,n,h)
 selected=lock['profiles'][args.profile];source_mode='local';archive_sha=None;local=args.eigen_root
 if args.fetch_official:
  require(args.download_cache is not None,'--fetch-official needs an explicitly named new --download-cache');cache=args.download_cache.resolve();require(not any(x in cache.parents for x in protected) and not any(x.casefold()=='libraries'for x in cache.parts),'download cache must be outside canonical sources and sketchbook');raw,archive_sha=fetch_official(lock,cache);source_mode='official-pinned-archive'
 elif args.upstream_archive:
  raw,archive_sha=read_archive_path(args.upstream_archive,lock);source_mode='provided-pinned-archive'
 else:
  if local is None and os.environ.get('CONTROLLIBRARY_EIGEN_ROOT'):local=Path(os.environ['CONTROLLIBRARY_EIGEN_ROOT'])
  if local is None:local=HERE/'build/performance/dependencies/eigen/cmeel.prefix/include/eigen3'
  require(local.is_dir(),'provide --eigen-root, CONTROLLIBRARY_EIGEN_ROOT, --upstream-archive or explicit --fetch-official; no automatic download');raw=read_local(local,lock['upstream']['header_sha256'])
 require(sum(map(len,raw.values()))==lock['upstream']['header_total_bytes'],'upstream total-byte mismatch')
 cfg=selected['upstream_overlay'];changed={};patch=b''
 if cfg:
  patch=checked_file(DATA,cfg['patch'],cfg['sha256']);changed=overlay(patch,raw);require(set(changed)==set(cfg['postimages']),'overlay file inventory drift')
  for n,b in changed.items():require(H(raw[n])==cfg['postimages'][n]['before']and H(b)==cfg['postimages'][n]['after'],'overlay pre/post SHA mismatch: '+n)
 files={'src/'+n:changed.get(n,b)for n,b in raw.items()}
 for dest,n in selected['adapter_payload'].items():safe(dest);require(dest not in files,'duplicate source provider');files[dest]=checked_file(DATA,n,lock['canonical_provider_data_sha256'][n])
 for n,x in lock['licenses'].items():files['licenses/'+n]=checked_file(DATA,x['local_file'],x['sha256'])
 files['LICENSE-ControlLibrary-adapter.txt']=checked_file(DATA,lock['adapter_license'],lock['canonical_provider_data_sha256'][lock['adapter_license']]);provenance={'upstream_version':'3.4.1','revision':lock['upstream']['revision'],'adapter_package_version':lock['adapter_package']['version'],'profile':args.profile,'lock_sha256':H(lockbytes),'source_mode':source_mode,'source_archive_sha256':archive_sha,'raw_original_sha256':lock['upstream']['header_sha256'],'overlay_sha256':H(patch)if patch else None,'overlay_postimages':{n:H(b)for n,b in changed.items()},'license_sha256':{n:x['sha256']for n,x in lock['licenses'].items()},'status':'source-only package generation; no native, runtime or deployment claim'};files['docs/provenance.json']=(json.dumps(provenance,sort_keys=True,indent=2)+'\n').encode()
 if patch:files['docs/avr-compatibility-overlay.patch']=patch
 files['README.md']=("# ControlLibrary Eigen generated provider\n\nGenuine pinned upstream Eigen 3.4.1, with the ControlLibrary adapter (version 0.1.0). Not ArduinoEigen. Profile: "+args.profile+". "+selected['scope']+". Original upstream unchanged; "+str(len(changed))+" generated overlay files. See licenses and provenance. Local source generation is not a target compile/link/stack/runtime certificate. Do not mix provider variants. No installation, upload or publication.\n").encode()
 require(len({n.casefold()for n in files})==len(files),'case-insensitive path collision');require(not any(n.startswith('src/')and Path(n).suffix.lower()in('.cpp','.c','.cc','.s','.o','.a','.dll','.exe')for n in files),'unexpected compiled source in header dependency')
 summary={'profile':args.profile,'lock_sha256':H(lockbytes),'upstream_files':len(raw),'upstream_overlay_files':len(changed),'payload_files':len(files),'source_mode':source_mode,'source_archive_sha256':archive_sha,'status':'validated source-only; no compiler/install/flash'}
 if args.plan_sparse_layout:summary['sparse_local_layout_plan']=sparse_plan(raw,changed)
 if args.validate_only:return summary
 require(args.out is not None,'--out required unless --validate-only');out=args.out.resolve();receipt=out.with_suffix('.receipt.json');require(out.suffix.lower()=='.zip'and not out.exists()and not receipt.exists()and out.parent.is_dir()and not any(x.casefold()=='libraries'for x in out.parts)and not any(x in out.parents for x in protected) and (local is None or local.resolve()not in out.parents),'output must be new private ZIP outside source trees, not a sketchbook install')
 with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED,compresslevel=9)as z:
  for n,b in sorted(files.items()):
   i=zipfile.ZipInfo(ROOT+'/'+n,date_time=(1980,1,1,0,0,0));i.compress_type=zipfile.ZIP_DEFLATED;i.external_attr=0o100644<<16;z.writestr(i,b,compresslevel=9)
 with zipfile.ZipFile(out)as z:require(z.testzip()is None and sorted(z.namelist())==[ROOT+'/'+n for n in sorted(files)]and all(z.read(ROOT+'/'+n)==b for n,b in files.items()),'archive readback failed')
 summary.update({'archive_sha256':H(out.read_bytes()),'archive_bytes':out.stat().st_size,'installed':False,'uploaded':False,'desktop_sources_modified':False});receipt.open('x',encoding='utf-8',newline='\n').write(json.dumps({**summary,'payload':{n:{'sha256':H(b),'bytes':len(b)}for n,b in sorted(files.items())}},sort_keys=True,indent=2)+'\n');return summary
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--profile',required=True,choices=('modern-pristine','avr-stock-fixed'));p.add_argument('--expected-lock-sha');g=p.add_mutually_exclusive_group();g.add_argument('--eigen-root',type=Path);g.add_argument('--upstream-archive',type=Path);g.add_argument('--fetch-official',action='store_true');p.add_argument('--download-cache',type=Path);p.add_argument('--out',type=Path);p.add_argument('--validate-only',action='store_true');p.add_argument('--plan-sparse-layout',action='store_true');a=p.parse_args();print(json.dumps(assemble(a),sort_keys=True,indent=2))
