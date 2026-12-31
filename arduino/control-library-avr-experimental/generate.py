#!/usr/bin/env python3
"""Build a single source-only Arduino ControlLibrary AVR ZIP from exact
genuine provider ZIP and byte-locked ControlLibrary API overlay. No download,
native build, global install, flash, live project write, or upstream patch.
"""
from pathlib import Path,PurePosixPath
import argparse,hashlib,io,json,re,zipfile
D=Path(__file__).resolve().parent
LOCK='9812017fb5ee2b34f9520df37486429372d24c9270a120eca34f8624e4ff6a96'
H=lambda b:hashlib.sha256(b).hexdigest()
def req(c,m):
 if not c:raise ValueError(m)
def safe(n):
 p=PurePosixPath(n);req(p.parts and p.as_posix()==n and not p.is_absolute()and '..'not in p.parts and '\\'not in n and ':'not in n,'unsafe relative path '+n);return p
def build(provider_zip):
 lraw=(D/'control-api.lock.json').read_bytes();req(H(lraw)==LOCK,'exact control API lock');L=json.loads(lraw)
 raw=provider_zip.read_bytes();req(len(raw)==2090421 and H(raw)==L['provider_zip_sha256'],'exact source-only provider ZIP identity')
 with zipfile.ZipFile(io.BytesIO(raw))as z:
  req(z.testzip()is None and len(z.namelist())==628 and len(set(n.casefold()for n in z.namelist()))==628,'exact provider ZIP inventory/CRC')
  base={};prefix='ControlLibraryEigenAVRExperimental/'
  for n in z.namelist():
   req(n.startswith(prefix)and not n.endswith('/'),'provider package root mismatch');m=n[len(prefix):];safe(m);base[m]=z.read(n)
 pm=base['provenance/member-manifest.json'];P=json.loads(pm)
 req(P['raw_Eigen_files']==530 and P['raw_Eigen_modified']==0 and P['raw_AVRSTL_files']==36 and P['external_AVRSTL_forwarders']==34,'exact genuine provider profile scope')
 req(set(P['members'])==set(base)-{'provenance/member-manifest.json'} and all(H(base[n])==v['sha256']and len(base[n])==v['bytes']for n,v in P['members'].items()),'provider exact member manifest mismatch')
 O=Path(D/'files');actual={p.relative_to(O).as_posix()for p in O.rglob('*')if p.is_file()};req(actual==set(L['all_overlay_files']),'control overlay inventory mismatch')
 entries=dict(base);origin={n:'exact existing provider source' for n in base}
 # Keep upstream raw files and all provider compatibility source intact;
 # substitute only package metadata and examples' single public include.
 req('docs/EigenExperimentalProvider.md'not in entries and 'provenance/provider-member-manifest.json'not in entries,'provider preservation collision')
 entries['docs/EigenExperimentalProvider.md']=entries['README.md'];origin['docs/EigenExperimentalProvider.md']='unchanged provider guide historical scope'
 entries['provenance/provider-member-manifest.json']=pm;origin['provenance/provider-member-manifest.json']='exact original provider manifest'
 for n in ('examples/FixedCoreLUSmoke/FixedCoreLUSmoke.ino','examples/BoundedCoreSmoke/BoundedCoreSmoke.ino','examples/TwoTUProfile/demo.hpp'):
  z=entries[n];req(z.count(b'<ControlLibraryEigenPristineAVR.h>')==1,'exact example include preimage '+n);entries[n]=z.replace(b'<ControlLibraryEigenPristineAVR.h>',b'<ControlLibrary.h>');origin[n]='provider example logic preserved; only main include route changed'
 for n,h in sorted(L['all_overlay_files'].items()):
  safe(n);p=O/n;req(p.is_file()and O.resolve()in p.resolve().parents and H(p.read_bytes())==h,'overlay source SHA mismatch '+n)
  req(n not in entries or n in ('library.properties','README.md'),'unexpected provider collision '+n)
  entries[n]=p.read_bytes();origin[n]='exact ControlLibrary API/primary include/example overlay'
 entries['provenance/control-api.lock.json']=lraw;origin['provenance/control-api.lock.json']='exact API overlay lock'
 req(len(entries)==len(set(n.casefold()for n in entries)),'case collision')
 raw_E={n:v for n,v in base.items()if n.startswith('src/Eigen/')or n.startswith('src/unsupported/Eigen/')or n=='src/signature_of_eigen3_matrix_library'}
 raw_A={n:v for n,v in base.items()if n.startswith('src/control_library/arduino/avrstl/')}
 req(len(raw_E)==530 and len(raw_A)==36 and all(entries[n]==b for n,b in {**raw_E,**raw_A}.items()),'raw upstream source identity changed')
 compiled=[n for n in entries if n.startswith('src/')and PurePosixPath(n).suffix.lower()in('.c','.cc','.cpp','.cxx','.s','.asm')]
 req(compiled==['src/control_library/arduino/pristine_external/profile_anchor.cpp'],'unexpected library compiler TUs')
 props=entries['library.properties'].decode('ascii');req('name=ControlLibrary AVR Experimental' in props and 'includes=ControlLibrary.h' in props and 'depends='not in props,'not one self-contained Arduino library')
 ino=[n for n in entries if n.startswith('examples/')and n.endswith('.ino')]
 req(len(ino)==17,'exact examples menu inventory')
 # All direct API example sketches use the main umbrella; TwoTUProfile .ino
 # uses its local demo.hpp which itself includes the main umbrella.
 req(all((b'<ControlLibrary.h>'in entries[n]or n.endswith('/TwoTUProfile.ino')and b'<ControlLibrary.h>'in entries['examples/TwoTUProfile/demo.hpp'])for n in ino),'missing single public root include in examples')
 manifest={'status':'PRIVATE_SINGLE_ZIP_CONTROL_LIBRARY_AVR_EXPERIMENTAL_SOURCE_ONLY_NATIVE_PENDING','root':L['root'],'primary_header':'ControlLibrary.h','one_zip_self_contained_source':True,'raw_Eigen_files':len(raw_E),'raw_Eigen_modified':0,'raw_AVRSTL_files':len(raw_A),'upstream_compiler_TUs':0,'own_library_compiler_TUs':compiled,'control_api_lock_sha256':LOCK,'provider_zip_sha256':L['provider_zip_sha256'],'examples':sorted(ino),'actual_tiny_covariance_regression_required_before_delivery':True,'members':{n:{'sha256':H(v),'bytes':len(v),'origin':origin[n]}for n,v in sorted(entries.items())if n!='provenance/member-manifest.json'},'no_native_or_physical_claim':True}
 entries['provenance/member-manifest.json']=(json.dumps(manifest,indent=2,sort_keys=True)+'\n').encode()
 return L,entries,manifest
def zipbytes(L,entries):
 root=L['root'];req(root=='ControlLibraryAVRExperimental','unexpected package root');buf=io.BytesIO()
 with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9)as z:
  for n,v in sorted(entries.items()):
   i=zipfile.ZipInfo(root+'/'+safe(n).as_posix(),(1980,1,1,0,0,0));i.create_system=3;i.external_attr=0o100644<<16;i.compress_type=zipfile.ZIP_DEFLATED;z.writestr(i,v,compresslevel=9)
 out=buf.getvalue()
 with zipfile.ZipFile(io.BytesIO(out),'r')as z:
  req(z.testzip()is None and z.namelist()==[root+'/'+n for n in sorted(entries)],'single root ZIP integrity')
  req(all(z.read(root+'/'+n)==v for n,v in entries.items()),'ZIP readback mismatch')
 return out
def main():
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('--provider-zip',required=True,type=Path);g=a.add_mutually_exclusive_group(required=True);g.add_argument('--validate-only',action='store_true');g.add_argument('--out',type=Path);v=a.parse_args()
 L,E,M=build(v.provider_zip);z=zipbytes(L,E)
 if v.out:
  out=v.out.resolve();req(out.suffix.lower()=='.zip'and not out.exists()and out.parent.is_dir()and D.resolve()not in out.parents and out!=v.provider_zip.resolve(),'fresh private ZIP path required')
  with out.open('xb')as f:f.write(z)
  req(out.read_bytes()==z,'written ZIP bytes mismatch')
 result={k:M[k]for k in ('status','root','primary_header','one_zip_self_contained_source','raw_Eigen_files','raw_Eigen_modified','raw_AVRSTL_files','upstream_compiler_TUs','own_library_compiler_TUs','examples','actual_tiny_covariance_regression_required_before_delivery','no_native_or_physical_claim')};result.update(zip_bytes=len(z),zip_sha256=H(z),members=len(E),validate_only=v.validate_only)
 print(json.dumps(result,indent=2,sort_keys=True))
if __name__=='__main__':main()
