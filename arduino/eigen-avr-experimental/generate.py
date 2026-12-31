#!/usr/bin/env python3
"""Private source-only alternate Arduino provider. Local read-only sources;
optional fresh ZIP. No network, compiler, installation, upload, or patch.
"""
from pathlib import Path,PurePosixPath
import argparse,hashlib,io,json,re,zipfile
D=Path(__file__).resolve().parent
LOCK_SHA='ff6f47f4618029963412bf9aec04dfc969af180838335e34f810970d01a14a49'
H=lambda b:hashlib.sha256(b).hexdigest()
def req(c,m):
 if not c:raise ValueError(m)
def safe(n):
 p=PurePosixPath(n)
 req(p.parts and p.as_posix()==n and not p.is_absolute()and '..'not in p.parts and '\\'not in n and ':'not in n,'unsafe relative path '+n)
 return p
def checked(root,n,sha):
 safe(n);f=root/n
 req(re.fullmatch('[a-f0-9]{64}',sha) is not None and f.is_file()and root.resolve()in f.resolve().parents,'unbound/escaped file '+n)
 b=f.read_bytes();req(H(b)==sha,'SHA256 mismatch '+n);return b
def read_locks():
 p=D/'locks/package-profile.lock.json';req(H(p.read_bytes())==LOCK_SHA,'exact package-profile lock');lock=json.loads(p.read_bytes())
 el=checked(D,'locks/eigen-provider.lock.json',lock['eigen_provider_lock_sha256']);al=checked(D,'locks/avrstl-provider.lock.json',lock['avrstl_provider_lock_sha256']);E=json.loads(el);A=json.loads(al)
 req(E['upstream']['revision']=='28ded8800c26864e537852658428ab44c8399e87' and E['upstream']['header_count']==530 and len(E['upstream']['header_sha256'])==530,'exact Eigen lock')
 req(A['commit']=='d8552dbb453f16153c7bece306bbc9982c273da5' and A['file_count']==124 and len(A['files'])==124,'exact AVRSTL lock')
 return lock,E,A,el,al,p.read_bytes()
def local_inventory(root,folders):
 root=root.resolve();req(root.is_dir(),'missing source root')
 names=set()
 for n in folders:
  p=root/n;req(p.is_dir(),'missing required subtree '+n)
  for f in p.rglob('*'):
   if f.is_file():
    req(root in f.resolve().parents,'escaped inventory path')
    names.add(f.relative_to(root).as_posix())
 return names
def build(eigen,avr):
 lock,E,A,el,al,pl=read_locks();eigen=eigen.resolve();avr=avr.resolve()
 pins=E['upstream']['header_sha256'];actual=local_inventory(eigen,('Eigen','unsupported/Eigen'))|{'signature_of_eigen3_matrix_library'}
 req(actual==set(pins),'Eigen root inventory differs from pinned 530')
 raw={n:checked(eigen,n,v)for n,v in pins.items()}
 req(sum(len(v)for v in raw.values())==E['upstream']['header_total_bytes'],'exact raw Eigen size')
 # Verify entire source provenance including files not exported. Official
 # Git tree hashes make actual raw header subselection explicit.
 req(avr.is_dir(),'missing official AVRSTL root')
 actual_avr={f.relative_to(avr).as_posix()for f in avr.rglob('*')if f.is_file()};req(actual_avr==set(A['files']),'AVRSTL root does not match exact official 124 file inventory')
 apro={}
 for n,r in A['files'].items():
  z=checked(avr,n,r['sha256']);req(len(z)==r['size'] and hashlib.sha1(b'blob '+str(len(z)).encode()+b'\0'+z).hexdigest()==r['git_blob_sha1'],'AVRSTL original blob mismatch '+n);apro[n]=z
 # Exact source proposal, no additions invisible to lock.
 lfiles=lock['source_files'];actual_l={f.relative_to(D).as_posix()for sub in ('files','licenses')for f in (D/sub).rglob('*')if f.is_file()};req(actual_l==set(lfiles),'proposal source inventory differs')
 entries={};origin={}
 def put(n,b,kind):
  safe(n);req(n.casefold()not in {k.casefold()for k in entries},'duplicate/case-fold collision '+n);entries[n]=b;origin[n]=kind
 for n,b in sorted(raw.items()):put('src/'+n,b,'raw Eigen upstream byte-exact')
 for n,h in sorted(lfiles.items()):
  b=checked(D,n,h);m=n[6:]if n.startswith('files/')else n
  put(m,b,'private package profile/external adapter or exact license')
 # Verify official exact upstream licenses against original provider lock.
 for n,r in E['licenses'].items():req(H(entries['licenses/Eigen/'+n])==r['sha256'] and len(entries['licenses/Eigen/'+n])==r['bytes'],'upstream license identity')
 seed=set(lock['avrstl_angled_forwarders_from_actual_native_MD']);closure=set(seed);todo=list(seed)
 while todo:
  n=todo.pop();p=PurePosixPath(n)
  for x in re.findall(r'^\s*#\s*include\s*"([^"\n]+)"',apro[n].decode('utf-8',errors='replace'),re.M):
   q=(p.parent/safe(x)).as_posix();req(q in apro,'official quoted dependency missing '+q)
   if q not in closure:closure.add(q);todo.append(q)
 req(len(seed)==34 and len(closure)==36 and closure==set(lock['avrstl_raw_quote_dependency_closure']),'exact observed AVRSTL dependency closure')
 # Keep genuine relative quote include paths intact. Flat forwarding headers
 # are external code and no original provider file is edited. In particular
 # src/limits is the exact experimental external shim, never overwritten.
 rawbase='src/control_library/arduino/avrstl/'
 for n in sorted(closure):
  req(n.startswith('src/') and PurePosixPath(n).suffix.lower() not in ('.c','.cc','.cpp','.cxx','.s','.asm'),'non-header AVRSTL input')
  put(rawbase+n[4:],apro[n],'raw Arduino_AVRSTL byte-exact')
 for n in sorted(seed):
  short=n[4:];req('/'not in short and short!='limits','unexpected original stdlib root alias');target='control_library/arduino/avrstl/'+short
  put('src/'+short,('// Generated local forwarding header; original header below is unchanged.\n#include "'+target+'"\n').encode('ascii'),'external forwarding header')
 put('licenses/Arduino_AVRSTL/LICENSE',apro['LICENSE'],'raw Arduino_AVRSTL repo license')
 put('licenses/Arduino_AVRSTL/README.md',apro['README.md'],'raw Arduino_AVRSTL project notice')
 put('provenance/eigen-provider.lock.json',el,'exact original provider lock')
 put('provenance/avrstl-provider.lock.json',al,'exact original provider lock')
 put('provenance/package-profile.lock.json',pl,'exact experimental package lock')
 # The only compiled C++ library TU is our explicit profile anchor. Sketch
 # demo.cpp is outside src and participates only in the two-TU example.
 compiled=[n for n in entries if n.startswith('src/')and PurePosixPath(n).suffix.lower()in('.c','.cc','.cpp','.cxx','.s','.asm')]
 req(compiled==['src/control_library/arduino/pristine_external/profile_anchor.cpp'],'unexpected library compiler TU')
 req({n[4:]for n,k in origin.items()if k=='raw Eigen upstream byte-exact'}==set(pins)and all(entries['src/'+n]==raw[n]for n in pins),'raw canonical payload mismatch')
 req(all(entries[rawbase+n[4:]]==apro[n]for n in closure),'raw AVRSTL payload mismatch')
 props=entries['library.properties'].decode('ascii');req('name=ControlLibrary Eigen AVR Experimental' in props and 'includes=ControlLibraryEigenPristineAVR.h' in props and 'architectures=avr' in props and 'depends='not in props,'library resolution metadata')
 man={'status':'PRIVATE_SOURCE_ONLY_GENERATED_EXPERIMENTAL_AVR_EIGEN_NOT_NATIVE_OR_PUBLIC_RELEASE','root':lock['root'],'raw_Eigen_files':len(raw),'raw_Eigen_modified':0,'raw_AVRSTL_files':len(closure),'raw_AVRSTL_provider_blobs_verified':len(apro),'external_AVRSTL_forwarders':len(seed),'library_compiler_TUs':compiled,'explicit_external_private_semantic_redirects':True,'raw_upstream_patch_count':0,'package_profile_lock_sha256':LOCK_SHA,'members':{n:{'sha256':H(b),'bytes':len(b),'origin':origin[n]}for n,b in sorted(entries.items())},'no_native_or_hardware_claim':True}
 put('provenance/member-manifest.json',(json.dumps(man,indent=2,sort_keys=True)+'\n').encode('utf-8'),'generated exact manifest')
 return lock,entries,man
def zipbytes(lock,entries):
 root=lock['root'];req(root=='ControlLibraryEigenAVRExperimental','wrong root')
 z=io.BytesIO()
 with zipfile.ZipFile(z,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9)as f:
  for n,b in sorted(entries.items()):
   i=zipfile.ZipInfo(root+'/'+n,(1980,1,1,0,0,0));i.create_system=3;i.external_attr=0o100644<<16;i.compress_type=zipfile.ZIP_DEFLATED;f.writestr(i,b,compresslevel=9)
 result=z.getvalue()
 with zipfile.ZipFile(io.BytesIO(result),'r')as f:
  req(f.testzip() is None and f.namelist()==[root+'/'+n for n in sorted(entries)] and len(set(k.casefold()for k in f.namelist()))==len(entries),'ZIP inventory/CRC mismatch')
  for n,b in entries.items():req(f.read(root+'/'+n)==b,'ZIP readback mismatch '+n)
 return result
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--eigen-root',type=Path,required=True);ap.add_argument('--avrstl-root',type=Path,required=True);g=ap.add_mutually_exclusive_group(required=True);g.add_argument('--validate-only',action='store_true');g.add_argument('--out',type=Path);a=ap.parse_args()
 lock,entries,man=build(a.eigen_root,a.avrstl_root);z=zipbytes(lock,entries);summary={k:man[k]for k in ('status','root','raw_Eigen_files','raw_Eigen_modified','raw_AVRSTL_files','raw_AVRSTL_provider_blobs_verified','external_AVRSTL_forwarders','library_compiler_TUs','raw_upstream_patch_count','package_profile_lock_sha256','no_native_or_hardware_claim')};summary.update(member_count=len(entries),zip_bytes=len(z),zip_sha256=H(z),validate_only=a.validate_only,raw_file_tree_unchanged=True)
 if a.out:
  out=a.out.resolve();req(out.suffix.lower()=='.zip'and not out.exists()and out.parent.is_dir(),'output must be fresh private ZIP path')
  req(not any(out==r.resolve() or r.resolve()in out.parents for r in (a.eigen_root,a.avrstl_root,D)),'refusing write within any input source tree')
  with out.open('xb')as f:f.write(z)
  req(out.read_bytes()==z,'written ZIP bytes mismatch')
 print(json.dumps(summary,indent=2,sort_keys=True))
if __name__=='__main__':main()
