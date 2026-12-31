#!/usr/bin/env python3
"""Prospective canonical-name multi-arch ControlLibrary ZIP, source only.
Default is in-memory validation; optional --out only writes a brand-new private
ZIP. No CLI, installation, compiler, network, extraction or overwrite.
"""
from pathlib import Path, PurePosixPath
import argparse, hashlib, importlib.util, io, json, re, sys, zipfile
D=Path(__file__).resolve().parent
H=lambda b:hashlib.sha256(b).hexdigest()
V1='be4a108d84f235df26f9d74bc5a97f66473550de604887216c279f4b8a2e32d6'
V1_PROOF='9fe10e1a58e62d4fa7077903d966b1addfe613991b946e2433eba066f7b3fcd9'
ROOT='ControlLibrary'
VERSION='0.2.0'
OLD_INSTALL='ControlLibrary_AVR_Experimental'
GEN_MARK=b'''// Exact generation of this Arduino source package (not the desktop version).
#if defined(CONTROLLIBRARY_ARDUINO_PACKAGE_GENERATION)
#error "Conflicting ControlLibrary Arduino package generation; use one provider"
#endif
#define CONTROLLIBRARY_ARDUINO_PACKAGE_GENERATION 2
'''
def req(c,m):
 if not c:raise ValueError(m)
def load_v1():
 p=D/'plan.py';req(H(p.read_bytes())==V1,'exact prior source route plan')
 req(H((D/'planning-proof.json').read_bytes())==V1_PROOF,'exact prior source route proof')
 sys.dont_write_bytecode=True
 spec=importlib.util.spec_from_file_location('cl_multiarch_frozen_v1',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def properties(b):
 lines=b.decode('ascii').splitlines();pairs=[ln.split('=',1)for ln in lines if ln and not ln.startswith('#')]
 req(all(len(x)==2 for x in pairs)and len({x[0]for x in pairs})==len(pairs),'library properties malformed');return dict(pairs)
def san(name):return name.replace(' ','_')
def compat(props,arch):
 vals=props.get('architectures','*').split(',');return '*' in vals or arch in vals

def optimized(props,arch):return arch in props.get('architectures','').split(',')
def first_documented_distinguishing_rule(candidate,old,arch):
 # Narrow primary-rule model, not a simulator of full CLI dispatch. Candidate
 # tuple includes the post-install folder reported by actual CLI in future gate.
 cn,cf=candidate['props'],candidate['expected_installed_folder'];on,of=old['props'],old['observed_installed_folder']
 if compat(cn,arch)!=compat(on,arch):return ('architecture compatibility','new'if compat(cn,arch)else'old')
 stem='ControlLibrary';exact=lambda p,f:san(p['name'])==stem and f==stem
 if exact(cn,cf)!=exact(on,of):return ('exact library name AND folder match','new'if exact(cn,cf)else'old')
 return ('HOLD: rules beyond this narrow model needed','unproved')
def safe(n):
 p=PurePosixPath(n);req(p.parts and p.as_posix()==n and not p.is_absolute()and '..'not in p.parts and '\\'not in n and ':'not in n,'unsafe member '+n);return p

def build(a,m,base):
 e,r=base.build(a,m)
 old_props=properties(a['library.properties']);req(old_props['name']=='ControlLibrary AVR Experimental'and old_props['version']=='0.1.0'and old_props['architectures']=='avr'and old_props['includes']=='ControlLibrary.h','exact delivered legacy metadata')
 props='''name=ControlLibrary
version=0.2.0
author=ControlLibrary project contributors; Eigen and Arduino_AVRSTL upstream authors
maintainer=ControlLibrary project contributors
sentence=Self-contained ControlLibrary Arduino experiment with genuine original Eigen 3.4.1.
paragraph=One local ZIP and one ControlLibrary.h include; actual compiler selects AVR external or native standard library profile.
category=Data Processing
url=https://github.com/dodekm/ControlLibrary
architectures=*,avr,stm32,esp32
includes=ControlLibrary.h
'''.encode()
 np=properties(props);req(san(np['name'])==ROOT and np['version']==VERSION and 'depends'not in np,'canonical resolver identity')
 latest={}
 def replace(n,b,why):
  req(n in e and b!=e[n],'replacement preimage '+n);latest[n]={'before_v1':H(e[n]),'after':H(b),'why':why};e[n]=b
 replace('library.properties',props,'proposed exact canonical name/folder match, distinct version; explicit optimized target classes plus wildcard')
 n='src/ControlLibrary.h';q=e[n];req(q.count(b'#pragma once\n')==1 and b'CONTROLLIBRARY_ARDUINO_PACKAGE_GENERATION'not in q,'exact generation marker preimage')
 replace(n,q.replace(b'#pragma once\n',b'#pragma once\n'+GEN_MARK,1),'new identifiable package generation; no algorithm changes')
 readme=e['README.md']+b'''
## Installation and rollback (after this package passes native gates)

This successor's exact Arduino name and expected installed folder are both
`ControlLibrary`, version `0.2.0`; its primary header remains ControlLibrary.h.
The prior delivered `ControlLibrary AVR Experimental` version 0.1.0 ZIP is a
separate immutable rollback package, not an additional dependency.

Use ONE provider by default. Keep the prior ZIP and any edited examples outside
the Arduino `libraries` directory. First verify the old library's actual
name/version/folder and preserve user edits. Explicitly remove or move only the
old provider from sketchbook search before installing this ZIP through IDE's
Add .ZIP Library. Do not overwrite another existing ControlLibrary package or
folder. After install confirm the library name/version and ordinary compile's
selected source path. To roll back, first preserve any new edits and remove
only the exact new package, then reinstall the original saved 0.1.0 ZIP.
No automatic removal, overwrite, migration, or side-by-side support promise.

Both packages intentionally provide ControlLibrary.h. Canonical matching is
expected to prioritize this successor if both are present; actual resolver
checks for all intended targets must establish the exact selection before
release. Do not rely on that expectation in normal user installation or on
version as a tie-breaker. Do not mix Eigen libraries/profiles in one sketch.
'''
 replace('README.md',readme,'explicit one-library replacement, backup/rollback, collision warning')
 prior='provenance/member-manifest.json';p=json.loads(e[prior]);p.update(status='MULTIARCH_RESOLVER_V2B_SOURCE_ONLY_NATIVE_PENDING',root=ROOT,library_name=np['name'],library_version=VERSION,api_generation=2,expected_installed_folder=ROOT,legacy_observed_installed_folder=OLD_INSTALL,legacy_name=old_props['name'],legacy_version=old_props['version'],legacy_archive_sha256=base.A_SHA,prior_v1_plan_sha256=V1,prior_v1_plan_proof_sha256=V1_PROOF,collision_matrix_native_required=True,no_automatic_overwrite_or_uninstall=True)
 p['members']={n:{'sha256':H(b),'bytes':len(b)}for n,b in sorted(e.items())if n!=prior}
 replace(prior,(json.dumps(p,sort_keys=True,indent=2)+'\n').encode(),'regenerate exact canonical successor member manifest')
 req(len(e)==670 and len({n.casefold()for n in e})==670,'exact candidate inventory/case collision')
 raw=lambda d:{n:v for n,v in d.items()if n.startswith('src/Eigen/')or n.startswith('src/unsupported/Eigen/')or n=='src/signature_of_eigen3_matrix_library'}
 req(len(raw(e))==530 and raw(e)==raw(a)==raw(m),'byte-pristine genuine Eigen exact once')
 req(all(e[n]==b for n,b in a.items()if n.startswith('src/control_library/arduino/avrstl/')or n.startswith('src/control_library/embedded')or n.startswith('src/control_library/arduino/fixed_')),'raw AVRSTL or existing algorithms changed')
 # A source model of the documented first distinguishing priority only.
 candidate={'props':np,'expected_installed_folder':ROOT};old={'props':old_props,'observed_installed_folder':OLD_INSTALL}
 cases={}
 for arch in ('avr','stm32','esp32','samd','rp2040'):
  rule,expected=first_documented_distinguishing_rule(candidate,old,arch);req(expected=='new','unexpected resolver model '+arch)
  cases[arch]={'old_compatible':compat(old_props,arch),'new_compatible':compat(np,arch),'old_optimized':optimized(old_props,arch),'new_optimized':optimized(np,arch),'first_distinguishing_documented_rule':rule,'expected_not_native_observed':expected}
 # Unknown existing exact-name/folder generic package can tie/conflict; no
 # automatic overwrite allowed. Do not imply this model resolves such inputs.
 r.update(root=ROOT,library_name=np['name'],version=VERSION,expected_installed_folder=ROOT,legacy={'name':old_props['name'],'version':old_props['version'],'actual_prior_Linux_CLI_installed_folder_reported_by_root':OLD_INSTALL,'archive_sha256':base.A_SHA,'architecture':old_props['architectures']},v1_route_plan_sha256=V1,v1_route_proof_sha256=V1_PROOF,successor_only_v1_changes=latest,documented_resolver_model=cases,prospective_member_manifest_sha256=H(e[prior]),prior_status='root reported official Linux CLI install plus 17/17 Uno stock compiles for exact legacy; successor NOT executed',same_name_existing_generic_folder='HOLD; preserve, verify and explicitly resolve, never overwrite',recommendation='one provider; explicit old removal or move outside search, retain exact original ZIP and edits for rollback',no_native_selection_claim=True)
 r['status']='MULTIARCH_RESOLVER_V2B_SOURCE_ONLY_NATIVE_PENDING'
 for n,change in latest.items():
  req(n in r['changed_members'] and n in a,'exact V1 original change missing')
  r['changed_members'][n]={'before':H(a[n]),'after':H(e[n]),'why':r['changed_members'][n]['why']+'; '+change['why']}
 req(all(v['before']==H(a[n])and v['after']==H(e[n])for n,v in r['changed_members'].items()),'current prospective change table')
 req(all(v['after']==H(e[n])for n,v in r['new_members'].items()),'current prospective additions table')
 r['planned_members']=len(e)
 return e,r

def zipbytes(e):
 z=io.BytesIO()
 with zipfile.ZipFile(z,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9)as out:
  for n,b in sorted(e.items()):
   i=zipfile.ZipInfo(ROOT+'/'+safe(n).as_posix(),(1980,1,1,0,0,0));i.create_system=3;i.external_attr=0o100644<<16;i.compress_type=zipfile.ZIP_DEFLATED;out.writestr(i,b,compresslevel=9)
 raw=z.getvalue()
 with zipfile.ZipFile(io.BytesIO(raw))as out:
  req(out.testzip() is None and out.namelist()==[ROOT+'/'+n for n in sorted(e)]and all(out.read(ROOT+'/'+n)==b for n,b in e.items()),'single ZIP readback mismatch')
 return raw

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--avr',required=True,type=Path);p.add_argument('--modern',required=True,type=Path);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--validate-only',action='store_true');g.add_argument('--out',type=Path);args=p.parse_args()
 b=load_v1();a=b.readzip(args.avr,b.A_SHA,664,'ControlLibraryAVRExperimental');m=b.readzip(args.modern,b.M_SHA,543,'ControlLibraryEigen');e,r=build(a,m,b);e2,r2=build(a,m,b);req(e==e2 and r==r2,'route nondeterministic')
 # Compute in memory, no duplicate tree or ZIP unless root explicitly chooses a
 # fresh output in this isolated proposal's own directory.
 z=zipbytes(e);req(z==zipbytes(e2),'ZIP bytes nondeterministic')
 if args.out:
  out=args.out.resolve();req(out.parent==D and out.suffix.lower()=='.zip'and not out.exists()and out!=args.avr.resolve()and out!=args.modern.resolve(),'fresh private proposal directory ZIP path required')
  with out.open('xb')as f:f.write(z)
  req(out.read_bytes()==z,'written ZIP mismatch')
 r.pop('no_archive_or_live_or_native_write',None)
 r.update(no_archive_written=not bool(args.out),prospective_zip_sha256=H(z),prospective_zip_bytes=len(z),deterministic_in_memory=True,zip_written=bool(args.out),no_cli_or_live_or_install_or_native=True)
 print(json.dumps(r,sort_keys=True,indent=2))
if __name__=='__main__':main()
