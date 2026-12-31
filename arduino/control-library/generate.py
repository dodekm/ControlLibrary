#!/usr/bin/env python3
"""Reproduce the exact canonical ControlLibrary Arduino 0.2.0 source ZIP.

Use the two exact predecessor ZIPs and required compression runtime. No network,
compiler, install, upload or implicit overwrite. --validate-only writes nothing.
"""
from pathlib import Path
import argparse, hashlib, importlib.util, io, json, sys, zipfile, zlib

D=Path(__file__).resolve().parent
LOCK_SHA='7d4ba465e134b6f12872158d25a354b225b2d2ab1155578d9dc7167895077183'
H=lambda b:hashlib.sha256(b).hexdigest()

def require(ok, message):
    if not ok:
        raise ValueError(message)

def local_exact(name, sha):
    p=D/name
    require(p.parent==D and p.is_file() and not p.is_symlink()
            and p.resolve().parent==D, "Missing or redirected recipe file: "+name)
    b=p.read_bytes()
    require(H(b)==sha, "Recipe file SHA-256 mismatch: "+name)
    return b

def load_lock():
    lock=json.loads(local_exact("canonical.lock.json", LOCK_SHA))
    require(lock["schema"]==1 and lock["canonical_library_name"]=="ControlLibrary"
            and lock["canonical_version"]=="0.2.0", "Unexpected canonical recipe identity")
    for n,h in lock["frozen_recipe_files"].items():
        local_exact(n,h)
    evidence=lock["historical_marker_source_audit"]
    require(evidence["original_private_receipt_sha256"]=="29b87f6c026f44515ef8c000afd7ea6926a385ee97d18963485ee645d2a83916"
            and evidence["selected_prior_source_markers_absent"]
            and evidence["raw_machine_specific_audit_not_distributed"]
            and evidence["does_not_reproduce_native_source_audit"],
            "Unexpected historical source-audit provenance")
    return lock

def module(name, filename):
    # The locked internal snapshots are source inputs, not public CLIs.
    sys.dont_write_bytecode=True
    spec=importlib.util.spec_from_file_location(name,D/filename)
    require(spec is not None and spec.loader is not None,"Cannot load locked recipe module")
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

def exact_input(path, info):
    p=path.resolve(strict=True)
    require(p.is_file() and p.stat().st_size==info["bytes"],
            "Exact input ZIP size mismatch: "+path.name)
    require(H(p.read_bytes())==info["sha256"],
            "Exact input ZIP SHA-256 mismatch: "+path.name)
    return p

def output_path(path, inputs):
    p=path.resolve()
    # Do not place generated ZIPs inside the repository or recipe directory.
    top=D.parent.parent if D.parent.name=="arduino" else D
    require(p.suffix.lower()==".zip" and p.parent.is_dir()
            and not p.exists() and not path.is_symlink()
            and p!=top and top not in p.parents
            and not any(x.casefold()=="libraries" for x in p.parts)
            and all(p!=x for x in inputs),
            "Use a fresh private ZIP outside the source checkout/Arduino libraries")
    return p

def build(lock, avr, modern):
    compression=lock["compression"]["canonical_AVR_and_final"]
    require(".".join(map(str,sys.version_info[:3]))==compression["python"]
            and zlib.ZLIB_VERSION==zlib.ZLIB_RUNTIME_VERSION==compression["zlib"],
            "Exact archive generation requires Python 3.12.14 / zlib 1.3.2")
    v2=module("cl_canonical_v2b","plan-v2b-resolver.py")
    v3=module("cl_canonical_v3_guard","_v3_marker_guard.py")
    base=v2.load_v1()
    ainfo=lock["input_archives"]["avr_legacy"]
    minfo=lock["input_archives"]["modern_provider"]
    a=base.readzip(avr,ainfo["sha256"],ainfo["members"],ainfo["root"])
    m=base.readzip(modern,minfo["sha256"],minfo["members"],minfo["root"])
    e,r=v3.build(a,m,v2)
    again,r2=v3.build(a,m,v2)
    require(e==again and r==r2,"Nondeterministic source-member construction")
    z=v2.zipbytes(e)
    require(z==v2.zipbytes(again),"Nondeterministic archive stream")
    target=lock["output_archive"]
    require(len(e)==target["members"] and len(z)==target["bytes"]
            and H(z)==target["sha256"] and r["exact_v2b_archive_stream_verified"],
            "Canonical archive stream differs from the immutable 0.2.0 ZIP")
    manifest=e["provenance/member-manifest.json"]
    require(H(manifest)==target["member_manifest_sha256"],
            "Canonical member manifest mismatch")
    with zipfile.ZipFile(io.BytesIO(z)) as arc:
        require(arc.testzip() is None and len(arc.infolist())==target["members"]
                and arc.namelist()==[target["root"]+"/"+n for n in sorted(e)]
                and all(arc.read(target["root"]+"/"+n)==b for n,b in e.items()),
                "Canonical archive readback mismatch")
    return z,e

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--avr-zip",type=Path,required=True,help="Exact prior AVR 0.1.0 ZIP")
    parser.add_argument("--modern-zip",type=Path,required=True,help="Exact modern-pristine Eigen provider ZIP")
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate-only",action="store_true")
    mode.add_argument("--out",type=Path,help="Fresh private output ZIP outside the source checkout")
    args=parser.parse_args()
    lock=load_lock()
    avr=exact_input(args.avr_zip,lock["input_archives"]["avr_legacy"])
    modern=exact_input(args.modern_zip,lock["input_archives"]["modern_provider"])
    out=output_path(args.out,(avr,modern)) if args.out else None
    z,e=build(lock,avr,modern)
    if out:
        with out.open("xb") as file:
            file.write(z)
        require(out.read_bytes()==z,"Written ZIP byte mismatch")
        with zipfile.ZipFile(out) as arc:
            require(arc.testzip() is None and len(arc.infolist())==len(e),
                    "Written ZIP CRC/inventory mismatch")
    print(json.dumps({
        "library":"ControlLibrary 0.2.0","zip_sha256":H(z),"zip_bytes":len(z),
        "member_count":len(e),
        "member_manifest_sha256":H(e["provenance/member-manifest.json"]),
        "exact_V2b_stream_verified":True,"validate_only":args.validate_only,
        "output_written":bool(out),"native_or_install_or_upload":False},
        indent=2,sort_keys=True))

if __name__=="__main__":
    main()
