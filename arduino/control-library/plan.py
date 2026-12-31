#!/usr/bin/env python3
"""Read-only in-memory future multi-target ZIP route planning, not a release generator."""
from pathlib import Path, PurePosixPath
import argparse, hashlib, io, json, re, zipfile
H=lambda b:hashlib.sha256(b).hexdigest()
A_SHA='d74a36db098bf8d9dba5a2c10f42fe158c8cad9ac85e6f8895707d8ef9868766'
M_SHA='7147f226db33d9e5e33077046bd4fae4df44ea2348c1cdf78a690f1e77dcb105'
MA='src/control_library/arduino/arduino_eigen.hpp'
M_ADAPTER_SHA='1e00202659f00da2e743ecb89a334530c374e572c9039e9412f1167eea73a231'
OLD='control_library::arduino_pristine_external::'
NEW='control_library::arduino_profile::'
NAMES=('min','max','abs','round','F','B0','B1','A0','A1')
def require(c,m):
 if not c:raise ValueError(m)
def readzip(path,expected,count,root):
 raw=path.read_bytes();require(H(raw)==expected,'exact archive identity mismatch')
 with zipfile.ZipFile(io.BytesIO(raw)) as z:
  infos=z.infolist();require(len(infos)==count and len({p.filename.casefold() for p in infos})==count and z.testzip() is None,'inventory/CRC')
  data={}
  for i in infos:
   name=i.filename;require(name.startswith(root+'/')and not i.is_dir(),'archive root')
   n=name[len(root)+1:];p=PurePosixPath(n)
   require(p.parts and p.as_posix()==n and not p.is_absolute()and '..'not in p.parts and '\\'not in n and ':'not in n and (i.external_attr>>28)==8,'unsafe/nonregular member')
   data[n]=z.read(i)
 return data
def push():return ''.join(f'#pragma push_macro("{n}")\n'for n in NAMES)+''.join(f'#undef {n}\n'for n in NAMES)
def pop():return ''.join(f'#pragma pop_macro("{n}")\n'for n in reversed(NAMES))
MODERN='''// SPDX-License-Identifier: MIT
#pragma once
#if defined(__AVR__) || defined(ARDUINO_ARCH_AVR)
#error "Select the actual AVR compatibility branch, not the native-stdlib branch"
#endif
#if defined(CONTROLLIBRARY_EIGEN_AVR_COMPAT_ACTIVE) || defined(CONTROLLIBRARY_EIGEN_PRISTINE_EXTERNAL_AVR_ACTIVE) || defined(EIGEN_CORE_H) || defined(EIGEN_MACROS_H) || defined(EIGEN_CONSTANTS_H) || defined(EIGEN_STATIC_ASSERT_H)
#error "Include ControlLibrary first and do not mix Eigen providers"
#endif
#define CONTROLLIBRARY_EIGEN_NATIVE_STDLIB_ACTIVE 1
#include <control_library/arduino/arduino_eigen.hpp>
'''+push()+'''#include <control_library/arduino/pristine_external/bounded_eigen_storage_v2.hpp>
'''+pop()+'''
// Active ABI witness for this exact route. Not an exhaustive Eigen macro/ODR proof.
namespace control_library { namespace arduino_native_stdlib {
using FixedLayout=Eigen::Matrix<float,2,2,Eigen::ColMajor>;
using BoundedLayout=Eigen::Matrix<float,Eigen::Dynamic,Eigen::Dynamic,Eigen::ColMajor,2,2>;
#ifdef EIGEN_VECTORIZE
constexpr unsigned vectorized=1;
#else
constexpr unsigned vectorized=0;
#endif
#ifdef EIGEN_EXCEPTIONS
constexpr unsigned exceptions=1;
#else
constexpr unsigned exceptions=0;
#endif
#ifdef EIGEN_NO_DEBUG
constexpr unsigned no_debug=1;
#else
constexpr unsigned no_debug=0;
#endif
#ifdef EIGEN_NO_MALLOC
constexpr unsigned no_malloc=1;
#else
constexpr unsigned no_malloc=0;
#endif
#ifdef EIGEN_NO_IO
constexpr unsigned no_io=1;
#else
constexpr unsigned no_io=0;
#endif
template<typename Index,unsigned long... Values> struct ProfileTag{};
using Profile=ProfileTag<Eigen::Index,sizeof(Eigen::Index)*CHAR_BIT,sizeof(void*)*CHAR_BIT,
    sizeof(float),sizeof(double),sizeof(long double),FLT_MANT_DIG,DBL_MANT_DIG,LDBL_MANT_DIG,
    sizeof(FixedLayout),alignof(FixedLayout),sizeof(BoundedLayout),alignof(BoundedLayout),
    EIGEN_MAX_ALIGN_BYTES,EIGEN_MAX_STATIC_ALIGN_BYTES,EIGEN_STACK_ALLOCATION_LIMIT,
    Eigen::Matrix2f::IsRowMajor,vectorized,exceptions,no_debug,no_malloc,no_io,__cplusplus,1>;
__attribute__((noinline)) uint8_t profile_marker(Profile*);
}}
'''
DISPATCH='''// SPDX-License-Identifier: MIT
#pragma once
// Select from the actual compiler ABI, not a simulated board macro.
#if defined(ARDUINO_ARCH_AVR) && !defined(__AVR__)
#error "Conflicting Arduino architecture/compiler ABI"
#endif
#if defined(__AVR__)
#include <ControlLibraryEigenPristineAVR.h>
#else
#include <ControlLibraryEigenModern.h>
#endif
namespace control_library { namespace arduino_profile {
#if defined(__AVR__)
using Profile=arduino_pristine_external::Profile;
#else
using Profile=arduino_native_stdlib::Profile;
#endif
// Template specialization includes the active ABI tag in its own mangled name.
// This avoids relying only on an ordinary inline function under mismatched TUs.
template<typename P=Profile> inline bool profile_consistent(){
#if defined(__AVR__)
    return arduino_pristine_external::profile_marker(static_cast<P*>(nullptr))==0xA7u;
#else
    return arduino_native_stdlib::profile_marker(static_cast<P*>(nullptr))==0xC3u;
#endif
}
}}
'''
ANCHOR_MODERN='''#include <ControlLibraryEigen.h>
namespace control_library { namespace arduino_native_stdlib {
namespace { volatile const uint8_t marker=0xC3u; }
__attribute__((noinline)) uint8_t profile_marker(Profile*){return marker;}
}}
'''
def build(a,m):
 manifest=json.loads(a['provenance/member-manifest.json'])
 require(set(manifest['members'])==set(a)-{'provenance/member-manifest.json'},'base manifest inventory')
 require(all(H(a[n])==v['sha256'] and len(a[n])==v['bytes'] for n,v in manifest['members'].items()),'base member mismatch')
 raw=lambda data:{n:v for n,v in data.items() if n.startswith('src/Eigen/')or n.startswith('src/unsupported/Eigen/')or n=='src/signature_of_eigen3_matrix_library'}
 ar,mr=raw(a),raw(m);require(len(ar)==530 and ar==mr,'530 byte-pristine original files must coincide')
 modern_prov=json.loads(m['docs/provenance.json']);require(len(modern_prov['raw_original_sha256'])==530 and len(modern_prov['overlay_postimages'])==0,'modern original-only lock')
 require(all('src/'+n in ar and H(ar['src/'+n])==h for n,h in modern_prov['raw_original_sha256'].items()),'modern raw lock mismatch')
 ra={n:v for n,v in a.items()if n.startswith('src/control_library/arduino/avrstl/')};require(len(ra)==36,'raw AVRSTL inventory')
 require(H(m[MA])==M_ADAPTER_SHA,'exact S253 modern adapter mismatch')
 for n in ('COPYING.APACHE','COPYING.BSD','COPYING.GPL','COPYING.LGPL','COPYING.MINPACK','COPYING.MPL2','COPYING.README'):
  require(a['licenses/Eigen/'+n]==m['licenses/'+n],'upstream license differs '+n)
 e=dict(a);changes={};new={}
 def replace(n,b,why):
  require(n in a and n not in changes and b!=a[n], 'replace exact base '+n)
  e[n]=b;changes[n]={'before':H(a[n]),'after':H(b),'why':why}
 def add(n,b,why):
  require(n not in e and n not in new,'new member collision '+n)
  e[n]=b;new[n]={'after':H(b),'why':why}
 # Root stdlib forwarders cannot unconditionally shadow native libstdc++.
 # Deliberately no #pragma once: headers like cassert permit re-inclusion.
 forward=[]
 pattern=re.compile(rb'// Generated local forwarding header; original header below is unchanged\.\n#include "control_library/arduino/avrstl/([a-z0-9_.]+)"\n\Z')
 for n,b in a.items():
  if re.fullmatch(r'src/[a-z][a-z0-9_.]*',n) and n!='src/signature_of_eigen3_matrix_library':
   name=n[4:];match=pattern.fullmatch(b)
   if name=='limits':
    require(H(b)=='6538fe9abedd7c94122f7d1fe483ab152da2e6808c75dc57c868f52ddb06f11e','exact external AVR limits shim')
   else:
    require(match is not None and match[1].decode()==name and 'src/control_library/arduino/avrstl/'+name in ra,'unrecognized root shim '+n)
   pre=b'// Forward AVR only; modern GNU-family compiler uses its actual next native header.\n#if defined(__AVR__)\n'
   after=f'#elif defined(__GNUC__) || defined(__clang__)\n#include_next <{name}>\n#else\n#error "Native stdlib forwarding in this combined profile requires GNU include_next semantics"\n#endif\n'.encode()
   replace(n,pre+b+after,'actual AVR original forwarding body, native GCC include_next; no fake std types or global include guard')
   require(e[n][len(pre):len(pre)+len(b)]==b,'AVR branch bytes changed')
   forward.append(name)
 require(len(forward)==35,'exact 34 forwarding headers plus the external limits shim')
 add(MA,m[MA],'exact already native-tested modern adapter')
 add('src/ControlLibraryEigenModern.h',MODERN.encode(),'new guarded modern route and active ABI probe, native pending')
 replace('src/ControlLibraryEigen.h',DISPATCH.encode(),'neutral actual-compiler profile dispatch; active templated tag')
 primary='src/ControlLibrary.h';require(a[primary].count(b'<ControlLibraryEigenPristineAVR.h>')==1,'main route exact preimage')
 replace(primary,a[primary].replace(b'<ControlLibraryEigenPristineAVR.h>',b'<ControlLibraryEigen.h>'),'one primary include uses actual compiler dispatch')
 anchor='src/control_library/arduino/pristine_external/profile_anchor.cpp';require(a[anchor].endswith(b'\n'),'anchor newline')
 replace(anchor,b'#if defined(__AVR__)\n'+a[anchor]+b'#else\n'+ANCHOR_MODERN.encode()+b'#endif\n','one compiler TU; exact AVR original body, new native active tag owner')
 menus=[];example_refs=0
 for n,b in a.items():
  if n.startswith('examples/') and n.endswith(('.ino','.cpp','.hpp')):
   if n.endswith('.ino'):menus.append(n)
   if OLD.encode() in b:
    example_refs+=b.count(OLD.encode());replace(n,b.replace(OLD.encode(),NEW.encode()),'only neutral active ABI witness spelling; method logic unchanged')
 require(len(menus)==17 and example_refs==20,'exact public example inventory and marker/type references')
 add('docs/ModernEigenProvider.md',m['README.md'],'unchanged historical modern provider guide')
 add('provenance/modern-provider-provenance.json',m['docs/provenance.json'],'exact original modern provider receipt')
 if m['LICENSE-ControlLibrary-adapter.txt']!=a['licenses/ControlLibrary-adapter-MIT.txt']:
  add('licenses/Modern-ControlLibrary-adapter.txt',m['LICENSE-ControlLibrary-adapter.txt'],'preserve separate exact original rights notice')
 add('docs/AVRSingleZipPrevious.md',a['README.md'],'unchanged historical AVR-only package scope')
 add('provenance/avr-singlezip-member-manifest.json',a['provenance/member-manifest.json'],'exact predecessor member manifest')
 props='''name=ControlLibrary Arduino Experimental
version=0.1.0
author=ControlLibrary project contributors; Eigen and Arduino_AVRSTL upstream authors
maintainer=ControlLibrary project contributors
sentence=Self-contained ControlLibrary Arduino experiment with genuine original Eigen 3.4.1.
paragraph=One local ZIP and one ControlLibrary.h include; actual compiler selects AVR external or native standard library profile.
category=Data Processing
url=https://github.com/dodekm/ControlLibrary
architectures=*
includes=ControlLibrary.h
'''
 replace('library.properties',props.encode(),'one self-contained library, no depends or unsupported board hard ban; board-specific proof required')
 guide='''# Future ControlLibrary Arduino single-ZIP candidate

SOURCE-ONLY route plan, not an accepted Arduino release. One library folder,
`#include <ControlLibrary.h>`, ordinary IDE board selection and examples.
Installed separately from other ControlLibrary/Eigen provider variants.

Actual AVR compiler selects the existing experimental original-file Eigen
external adapter and genuine selected AVRSTL headers. AVR-specific external
private semantic changes remain disclosed; raw upstream files are not changed.
Actual non-AVR GNU-family compiler selects the unchanged modern Eigen adapter,
its own native standard library (root forwarders use include_next), and no AVR
adapter semantics. All 530 original Eigen files occur exactly once.

Common portable and genuine fixed-state-space, Gramian, Krylov and LQR APIs
remain the exact predecessor implementations. Finite-max Matrix/Map helpers
remain actual Eigen types. No cap is added for native architectures. Full
native Eigen dynamic/modules, heap/stack, board memory and precision are not
certified merely because headers are visible. Validate native build and actual
runtime independently for each used method; stock AVR Half/cache/width paths
are still unproven. No physical deployment, hardware I/O or release claim.

The main header must be the first Eigen provider in each C++ TU. Use the same
profile/flags throughout and call `control_library::arduino_profile::profile_consistent()`.
Active mangled tags detect selected ABI mismatches, not foreign inactive TUs
or all ODR-affecting custom macros. No manual flags are needed for intended
stock board defaults. Target-specific local core/toolchain prerequisites and
ordinary CLI/IDE discovery are separate from this source plan.
'''
 replace('README.md',guide.encode(),'explicit pending multi-target route and caveats')
 prior='provenance/member-manifest.json';del e[prior]
 require(all(e[n]==b for n,b in {**ar,**ra}.items()),'raw upstream postimage mismatch')
 frozen=[n for n in a if n.startswith('src/control_library/embedded') or n.startswith('src/control_library/arduino/fixed_') or n.startswith('src/control_library/arduino/pristine_external/') and n!=anchor or n in ('src/ControlLibraryEmbedded.h','src/ControlLibraryEigenPristineAVR.h')]
 require(all(e[n]==a[n] for n in frozen),'existing API/AVR external or bounded helper changed')
 compile=[n for n in e if n.startswith('src/')and PurePosixPath(n).suffix.lower()in('.c','.cc','.cpp','.cxx','.s','.asm')];require(compile==[anchor],'unexpected recursive compiler TUs')
 require(len({n.casefold()for n in e})==len(e),'casefold path collision')
 # Explicitly no generated native archive in this planning step; only inventory SHA.
 pm={'status':'MULTIARCH_SOURCE_ROUTE_PLAN_NOT_NATIVE_NOT_RELEASE','raw_Eigen_files':530,'raw_Eigen_modified':0,'raw_AVRSTL_files':36,'root_conditional_forwarders':sorted(forward),'old_exact_avr_archive_sha256':A_SHA,'old_exact_modern_archive_sha256':M_SHA,'members':{n:{'sha256':H(b),'bytes':len(b)}for n,b in sorted(e.items())}}
 e[prior]=(json.dumps(pm,sort_keys=True,indent=2)+'\n').encode();changes[prior]={'before':H(a[prior]),'after':H(e[prior]),'why':'regenerate exact planned inventory'}
 return e,{'status':pm['status'],'prior_inputs':{'AVR':A_SHA,'modern':M_SHA,'modern_adapter':M_ADAPTER_SHA},'root':'ControlLibraryArduino','planned_members':len(e),'preserved_existing_members':len(a)-len(changes),'changed_members':changes,'new_members':new,'raw_Eigen_exact_once':len(ar),'raw_Eigen_modifications':0,'raw_AVRSTL_unchanged':len(ra),'unchanged_existing_API_AVR_headers':frozen,'conditional_stdlib_forwarders':sorted(forward),'examples':sorted(menus),'neutral_marker_type_references':example_refs,'planned_only_own_library_TU':compile,'prospective_member_manifest_sha256':H(e[prior]),'no_archive_or_live_or_native_write':True,'requires_actual_default_build_and_runtime_matrix':True}

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--avr',required=True,type=Path);p.add_argument('--modern',required=True,type=Path);args=p.parse_args()
 a=readzip(args.avr,A_SHA,664,'ControlLibraryAVRExperimental');m=readzip(args.modern,M_SHA,543,'ControlLibraryEigen')
 e,r=build(a,m);e2,r2=build(a,m);require(e==e2 and r==r2,'nondeterministic planning');r['deterministic_in_memory']=True
 print(json.dumps(r,sort_keys=True,indent=2))
if __name__=='__main__':main()

