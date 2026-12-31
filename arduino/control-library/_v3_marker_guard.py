# Internal frozen V3 build function; call generate.py, not this module.
from pathlib import Path
import argparse,hashlib,importlib.util,json,sys,zlib,zipfile,io
D=Path(__file__).resolve().parent
H=lambda b:hashlib.sha256(b).hexdigest()
V2B='e8a939f4552e576433210ed93f11a5631b657a8bfc467a38cac117f4728a7eb3'
V2B_PROOF='b604b883c912db5f6f57905addd5316bccc850572da9436181c4c425e922e651'
V2B_ZIP='43d9826bd083e2e153401257b64763d459a7cb780ad46a84b9018f3215f75508'
V2B_MANIFEST='8f65328eabd582f65b7d584d79557109aa5dc88ef97b4a408ce658e2d7c19a35'
SOURCE_AUDIT='29b87f6c026f44515ef8c000afd7ea6926a385ee97d18963485ee645d2a83916'
N='src/ControlLibraryEigenModern.h'
COND=b'#if defined(__STD_HEADER_LIMITS) || defined(__STD_HEADER_COMPLEX) || defined(__HEADER_STD_STRING) || defined(__UCLIBCXX_MAJOR__)\n'
PRE=COND+b'#error "CL_MODERN_FOREIGN_AVRSTL_PRE: native standard library profile cannot mix AVRSTL headers"\n#endif\n'
POST=COND+b'#error "CL_MODERN_FOREIGN_AVRSTL_POST: foreign AVRSTL marker reached native standard library profile"\n#endif\n'
DOC=b'''\nThe native-stdlib route additionally rejects the four known AVRSTL provider\nmarkers before and after its native adapter/bounded-storage includes. This is\na narrow fail-closed mixed-provider diagnostic, not a complete stdlib identity\nproof or an architecture-based algorithm cap. Actual include closure, native\ncompiler behavior and negative mixed-provider tests remain required.\n'''
def req(c,m):
 if not c:raise ValueError(m)
def build(a,modern,v2):
 b=v2.load_v1();e,r=v2.build(a,modern,b);old=dict(e);manifest='provenance/member-manifest.json'
 req(H(e[manifest])==V2B_MANIFEST,'exact V2b member manifest mismatch')
 # ZIP compressed bytes depend on zlib implementation; require exact author
 # compression environment and previous prospective byte stream, not merely
 # equal source member hashes, for this materialization.
 req(sys.version_info[:3]==(3,12,14) and zlib.ZLIB_RUNTIME_VERSION=='1.3.2' and zlib.ZLIB_VERSION=='1.3.2' and H(v2.zipbytes(e))==V2B_ZIP,'exact author compression runtime or previous ZIP stream mismatch')
 pre=b'#define CONTROLLIBRARY_EIGEN_NATIVE_STDLIB_ACTIVE 1\n';post=b'#pragma pop_macro("min")\n'
 x=e[N];req(x.count(pre)==1 and x.count(post)==1 and not any(m in x for m in (b'__STD_HEADER_LIMITS',b'__STD_HEADER_COMPLEX',b'__HEADER_STD_STRING',b'__UCLIBCXX_MAJOR__')),'exact V2b modern header preimage')
 e[N]=x.replace(pre,PRE+pre,1).replace(post,post+POST,1)
 req(e[N].replace(PRE,b'',1).replace(POST,b'',1)==x,'modern header reverse identity')
 e['README.md']+=DOC;req(e['README.md'][:-len(DOC)]==old['README.md'],'doc-only reverse identity')
 p=json.loads(e[manifest]);p.update(status='MULTIARCH_V3_MODERN_MARKER_GUARD_SOURCE_ONLY_NATIVE_PENDING',v2b_member_manifest_sha256=V2B_MANIFEST,v2b_prospective_zip_sha256=V2B_ZIP,v2b_proof_sha256=V2B_PROOF,modern_marker_source_audit_sha256=SOURCE_AUDIT,modern_foreign_marker_guard='before native adapter and after bounded-storage include; no change when markers absent',native_marker_negative_gate_required=True)
 p['members']={n:{'sha256':H(data),'bytes':len(data)}for n,data in sorted(e.items())if n!=manifest};e[manifest]=(json.dumps(p,sort_keys=True,indent=2)+'\n').encode()
 delta=sorted(n for n in old if old[n]!=e[n]);req(set(e)==set(old)and delta==sorted([N,'README.md',manifest])and len(e)==670,'scope drift beyond marker guard/guide/member manifest')
 req(all(e[n]==old[n] for n in set(e)-set(delta)),'non-target member changed')
 raw=lambda d:{n:v for n,v in d.items()if n.startswith('src/Eigen/')or n.startswith('src/unsupported/Eigen/')or n=='src/signature_of_eigen3_matrix_library'}
 req(len(raw(e))==530 and raw(e)==raw(a)==raw(modern),'raw upstream exact once')
 req(all(e[n]==a[n] for n in a if n.startswith('src/control_library/arduino/avrstl/')or n.startswith('src/control_library/embedded')or n.startswith('src/control_library/arduino/fixed_')),'raw AVRSTL/common algorithm source changed')
 req(all(e[n]==old[n]for n in old if n.startswith('examples/')or n=='src/ControlLibraryEigenPristineAVR.h'or n.startswith('src/control_library/arduino/pristine_external/')),'existing examples/AVR implementation changed')
 inc={n:{'before_v2b_sha256':H(old[n]),'after_sha256':H(e[n]),'before_bytes':len(old[n]),'after_bytes':len(e[n])}for n in delta}
 r['status']=p['status'];r['guard_increment_from_v2b']=inc;r['modern_marker_source_audit_sha256']=SOURCE_AUDIT;r['prospective_member_manifest_sha256']=H(e[manifest]);r['new_members'][N]['after']=H(e[N]);r['new_members'][N]['why']+='; narrow foreign AVRSTL pre/post marker rejection'
 for n in ('README.md',manifest):r['changed_members'][n]['after']=H(e[n]);r['changed_members'][n]['why']+='; exact marker guard scope/receipt'
 req(all(v['before']==H(a[n])and v['after']==H(e[n])for n,v in r['changed_members'].items())and all(v['after']==H(e[n])for n,v in r['new_members'].items()),'current prospective member table drift')
 r.update(unchanged_members_vs_v2b=667,exact_v2b_archive_stream_verified=True,guard_macro_definition_or_mutation_when_absent=False,known_marker_mask_cases=256,source_guard_native_execution_pending=True)
 return e,r

