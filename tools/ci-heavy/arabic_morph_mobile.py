#!/usr/bin/env python3
"""Hosted standalone Arabic morphology mobile SDK build/install/run qualification.

Uses the existing synthetic C ABI contract; no model/data downloads or training.
Device slices are cross-compiled; only named simulator/emulator targets are run.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[2]


def sdk_abi():
    header = (ROOT / 'src/arabic_morph.h').read_text(encoding='utf-8')
    match = re.search(r'^#define[ \t]+CRISPEMBED_AR_MORPH_ABI_VERSION[ \t]+([0-9]+)\b', header, re.M)
    if not match or int(match[1]) < 4:
        raise ValueError('Expected Arabic morphology SDK ABI 4 or newer')
    return int(match[1])


def digest(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['ios', 'android-build', 'android-finish'])
    a = p.parse_args()
    if os.environ.get('GITHUB_ACTIONS') != 'true': raise ValueError('Hosted only')
    out, scratch = Path(os.environ['HEAVY_OUT']), Path(os.environ['HEAVY_SCRATCH'])
    out.mkdir(parents=True, exist_ok=True); scratch.mkdir(parents=True, exist_ok=True)
    abi = sdk_abi()
    consumer_marker = f'arabic-morph installed C ABI{abi} consumer: OK'
    report = {'source':subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
        'run':os.environ['GITHUB_RUN_ID'], 'mode':a.mode, 'passed':False, 'runtime_ABI':abi,
        'model_or_database_downloads':False, 'physical_device_execution':False}
    sdk = scratch / 'sdk'
    def run(label, argv, env=None):
        with (out / (label + '.stdout')).open('wb') as stdout, (out / (label + '.stderr')).open('wb') as stderr:
            subprocess.run(list(map(str,argv)), env=env, stdout=stdout, stderr=stderr, check=True, timeout=600)
    def build(label, flags):
        b = scratch / ('build-' + label)
        prefix = scratch / ('install-' + label)
        run('configure-' + label, ['cmake','-S',ROOT/'tools/arabic_morph','-B',b,'-DCMAKE_BUILD_TYPE=Release',
            '-DCMAKE_INSTALL_PREFIX='+str(prefix), '-DBUILD_TESTING=ON', *flags])
        run('build-' + label, ['cmake','--build',b,'--target','crispembed-ar-morph','test-arabic-morph','-j2'])
        run('install-' + label, ['cmake','--install',b])
        report.setdefault('slices',{})[label] = {'cmake_flags':flags,
            'installed_files':[{ 'path':str(x.relative_to(prefix)), 'sha256':digest(x)} for x in sorted(prefix.rglob('*')) if x.is_file()]}
        return b, prefix
    def package(name):
        archive = Path(os.environ['SDK_OUT']) / name
        archive.parent.mkdir(parents=True, exist_ok=True)
        def clean(info):
            info.uid=info.gid=0;info.uname=info.gname='';info.mtime=0
            return info
        with tarfile.open(archive, 'w:gz') as tar:
            for f in sorted(sdk.rglob('*')):tar.add(f, arcname=str(f.relative_to(sdk)), recursive=False, filter=clean)
        report['SDK']={'name':name,'sha256':digest(archive),'bytes':archive.stat().st_size}
        return archive
    try:
        if a.mode == 'ios':
            assert platform.system() == 'Darwin' and platform.machine() == 'arm64'
            slices={}
            for label, platform_sdk in [('ios-arm64','iphoneos'),('ios-arm64-simulator','iphonesimulator')]:
                sysroot=subprocess.check_output(['xcrun','--sdk',platform_sdk,'--show-sdk-path'],text=True).strip()
                b, prefix=build(label,['-DCMAKE_SYSTEM_NAME=iOS','-DCMAKE_OSX_ARCHITECTURES=arm64',
                    '-DCMAKE_OSX_DEPLOYMENT_TARGET=15.0','-DCMAKE_OSX_SYSROOT='+sysroot,'-DCRISPEMBED_AR_MORPH_STATIC=ON'])
                slices[label]=(b,prefix,sysroot)
            sdk.mkdir()
            run('xcframework',['xcodebuild','-create-xcframework',
                '-library',slices['ios-arm64'][1]/'lib/libcrispembed-ar-morph.a','-headers',slices['ios-arm64'][1]/'include',
                '-library',slices['ios-arm64-simulator'][1]/'lib/libcrispembed-ar-morph.a','-headers',slices['ios-arm64-simulator'][1]/'include',
                '-output',sdk/'CrispEmbedArabicMorph.xcframework'])
            shutil.copytree(slices['ios-arm64'][1]/'share',sdk/'share')
            archive=package('crispembed-arabic-morph-ios-xcframework.tar.gz')
            extracted=scratch/'installed-sdk'
            with tarfile.open(archive) as tar:tar.extractall(extracted,filter='data')
            simulator_slice=extracted/'CrispEmbedArabicMorph.xcframework/ios-arm64-simulator'
            consumer=scratch/'installed-consumer'
            run('installed-consumer-link',['xcrun','--sdk','iphonesimulator','clang','-arch','arm64',
                '-mios-simulator-version-min=15.0','-isysroot',slices['ios-arm64-simulator'][2],
                ROOT/'tests/arabic_morph_sdk_consumer.c','-I'+str(simulator_slice/'Headers'),
                simulator_slice/'libcrispembed-ar-morph.a','-lc++','-o',consumer])
            devices=json.loads(subprocess.check_output(['xcrun','simctl','list','devices','available','-j']))
            runtime,device=next((r,d) for r,ds in sorted(devices['devices'].items(),reverse=True)
                if 'iOS' in r for d in ds if d['name'].startswith('iPhone'))
            subprocess.run(['xcrun','simctl','boot',device['udid']],check=False)
            run('simulator-boot',['xcrun','simctl','bootstatus',device['udid'],'-b'])
            b=slices['ios-arm64-simulator'][0]
            contract=next(x for x in b.rglob('test-arabic-morph') if x.is_file())
            report['simulator_contract_binary']={'name':contract.name,'sha256':digest(contract),
                'bundle_layout':str(contract.relative_to(b))}
            (scratch/'test-tmp').mkdir()
            run('simulator-contract',['xcrun','simctl','spawn',device['udid'],contract],
                env=dict(os.environ,SIMCTL_CHILD_TMPDIR=str(scratch/'test-tmp')))
            run('simulator-installed-consumer',['xcrun','simctl','spawn',device['udid'],consumer])
            assert 'arabic-morph contract: OK' in (out/'simulator-contract.stdout').read_text()
            assert consumer_marker in (out/'simulator-installed-consumer.stdout').read_text()
            report['execution']={'target':'iOS arm64 Simulator','runtime':runtime,'full_synthetic_contract':True,
                                 'installed_archive_C_consumer':True,'device_arm64':'build only'}
        elif a.mode == 'android-build':
            ndk=Path(os.environ.get('ANDROID_NDK_LATEST_HOME') or os.environ['ANDROID_NDK_HOME'])
            compiler_dir=ndk/'toolchains/llvm/prebuilt/linux-x86_64/bin'
            run_dir=Path(os.environ['ANDROID_RUN']);run_dir.mkdir(parents=True,exist_ok=True)
            for abi in ('arm64-v8a','x86_64'):
                b,prefix=build(abi,['-DCMAKE_TOOLCHAIN_FILE='+str(ndk/'build/cmake/android.toolchain.cmake'),
                    '-DANDROID_ABI='+abi,'-DANDROID_PLATFORM=android-24','-DANDROID_STL=c++_static'])
                destination=sdk/'jniLibs'/abi;destination.mkdir(parents=True)
                library=prefix/'lib/libcrispembed-ar-morph.so'
                shutil.copyfile(library,destination/library.name)
                needed=subprocess.check_output([str(compiler_dir/'llvm-readelf'),'-d',str(library)],text=True)
                report['slices'][abi]['needed']=re.findall(r'\(NEEDED\).*\[(.*?)\]',needed)
                assert not any('c++_shared' in v for v in report['slices'][abi]['needed'])
                if abi=='x86_64':
                    shutil.copyfile(b/'test-arabic-morph',run_dir/'test-arabic-morph')
            shutil.copytree(prefix/'include',sdk/'include');shutil.copytree(prefix/'share',sdk/'share')
            # Static libc++ is shipped inside the Android .so, so include the
            # supplying NDK's legal notices in addition to the Arabic port's.
            notice_files=[x for x in (ndk/'NOTICE',ndk/'NOTICE.toolchain',
                ndk/'toolchains/llvm/prebuilt/linux-x86_64/NOTICE') if x.is_file()]
            if not notice_files: raise ValueError('Supplying Android NDK notices are missing')
            report['NDK_notices']=[]
            for index,notice in enumerate(notice_files):
                target=sdk/'share/licenses/crispembed-ar-morph'/('Android-NDK-'+str(index)+'-'+notice.name)
                shutil.copyfile(notice,target)
                report['NDK_notices'].append({'path':str(target.relative_to(sdk)),'sha256':digest(target)})
            archive=package('crispembed-arabic-morph-android-jnilibs.tar.gz')
            extracted=scratch/'installed-sdk'
            with tarfile.open(archive) as tar:tar.extractall(extracted,filter='data')
            shipped=extracted/'jniLibs/x86_64/libcrispembed-ar-morph.so'
            run('installed-consumer-link',[compiler_dir/'x86_64-linux-android24-clang',ROOT/'tests/arabic_morph_sdk_consumer.c',
                '-I'+str(extracted/'include'),shipped,'-o',run_dir/'installed-consumer'])
            shutil.copyfile(shipped,run_dir/shipped.name)
            report['NDK']=ndk.name
            report['execution']={'arm64-v8a':'build only','x86_64':'awaiting emulator execution'}
        else:
            run_dir=Path(os.environ['ANDROID_RUN'])
            report['build_report']=json.loads((out/'mobile-android-build.json').read_text())
            for name,marker in [('contract','arabic-morph contract: OK'),('consumer',consumer_marker)]:
                output=run_dir/(name+'.stdout')
                assert output.is_file() and marker in output.read_text(), 'Emulator '+name+' did not pass'
                shutil.copyfile(output,out/('android-'+name+'.stdout'))
            report['execution']={'target':'Android x86_64 emulator','api':(run_dir/'api.txt').read_text().strip(),
                'full_synthetic_contract':True,'installed_archive_C_consumer':True,'arm64-v8a':'build only'}
        report['passed']=True
    except BaseException as exc:
        report['failure']={'type':type(exc).__name__,'message':str(exc)}
        raise
    finally:
        (out/('mobile-'+a.mode+'.json')).write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
