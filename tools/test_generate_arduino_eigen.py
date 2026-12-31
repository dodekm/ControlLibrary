#!/usr/bin/env python3
"""Optional offline provider-generator regression using a supplied pinned local include root.
Creates only in-memory tar fixtures; never contacts GitLab, emits a provider ZIP,
compiles, installs or modifies any supplied upstream file. Not a default CTest.
"""
from pathlib import Path
import argparse,hashlib,io,json,runpy,tarfile
H=lambda b:hashlib.sha256(b).hexdigest();here=Path(__file__).resolve().parent;g=runpy.run_path(str(here/'generate_arduino_eigen.py'));root=here.parent;lock_path=root/'arduino/eigen/provider.lock.json';lock=json.loads(lock_path.read_bytes());data=root/'arduino/eigen';prefix='eigen-'+lock['upstream']['revision']+'/'

def fixture(rows):
 buffer=io.BytesIO()
 with tarfile.open(fileobj=buffer,mode='w')as t:
  for name,b,kind in rows:
   m=tarfile.TarInfo(name);m.mtime=0
   if kind=='symlink':m.type=tarfile.SYMTYPE;m.linkname='untrusted-target';t.addfile(m)
   else:m.size=len(b);t.addfile(m,io.BytesIO(b))
 return buffer.getvalue()

def must_reject(name,rows,fragment):
 try:g['read_archive_bytes'](fixture(rows),lock)
 except ValueError as e:
  if fragment not in str(e):raise AssertionError((name,str(e)))from e
 else:raise AssertionError('unsafe/missing input accepted: '+name)
 return name

def main():
 p=argparse.ArgumentParser();p.add_argument('--eigen-root',type=Path,required=True);a=p.parse_args();raw=g['read_local'](a.eigen_root,lock['upstream']['header_sha256']);license={n:(data/v['local_file']).read_bytes()for n,v in lock['licenses'].items()};allfiles={**raw,**license}
 # This is an offline in-memory fixture of actual provided bytes, not a fetched archive.
 b=fixture([(prefix+n,v,'file')for n,v in sorted(allfiles.items())]+[(prefix+'ignored-upstream-note.txt',b'not an install header','file')]);out=g['read_archive_bytes'](b,lock);assert out==raw
 core=raw['Eigen/Core'];path=prefix+'Eigen/Core';controls=[]
 controls.append(must_reject('missing_members',[(path,core,'file')],'missing pinned upstream'))
 controls.append(must_reject('duplicate_member',[(path,core,'file'),(path,core,'file')],'unsafe/duplicate expected'))
 controls.append(must_reject('wrong_hash',[(path,core+b'X','file')],'official archive member mismatch'))
 controls.append(must_reject('path_escape',[('../unexpected',b'X','file')],'unsafe archive member'))
 controls.append(must_reject('expected_symlink',[(path,b'','symlink')],'unsafe/duplicate expected'))
 controls.append(must_reject('mixed_root',[(path,core,'file'),('eigen-other/Eigen/LU',raw['Eigen/LU'],'file')],'unsafe/duplicate expected'))
 patch=data/lock['profiles']['avr-stock-fixed']['upstream_overlay']['patch'];changed=g['overlay'](patch.read_bytes(),raw);assert set(changed)==set(lock['profiles']['avr-stock-fixed']['upstream_overlay']['postimages']) and all(H(v)==lock['profiles']['avr-stock-fixed']['upstream_overlay']['postimages'][n]['after']for n,v in changed.items())
 # Re-read all original bytes after the fixture, preserving source identity.
 assert g['read_local'](a.eigen_root,lock['upstream']['header_sha256'])==raw
 print(json.dumps({'status':'offline in-memory exact archive fixture PASS; not a fetched archive or native build','header_files':len(raw),'licenses':len(license),'negative_controls':controls,'overlay_exact_files':len(changed),'lock_sha256':H(lock_path.read_bytes())},indent=2,sort_keys=True))
if __name__=='__main__':main()
