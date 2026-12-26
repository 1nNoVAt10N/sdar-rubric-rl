"""Use the independently reviewed monitoring panel and the original discovery/calibration inputs."""
from common import ROOT, put, read, digest, require, sha
from metrics import cw_pairs

ORIG=ROOT.parent
Q=ORIG/'quality'
INPUT=ROOT/'inputs'


def build():
    monitor=read(Q/'manifest.json')
    require(monitor['digest']=='a01bcd325a64ad1ce8aaa5ad1880ed39f9ce7bf9ae3ae8bf7c5d0d7acfa1f4e9'
            and all(sha(ORIG/k)==v for k,v in monitor['frozen_files'].items()),'Monitor protocol drift')
    meta=read(ORIG/'inputs/manifest.json')
    y=dict(digest=monitor['digest'],blind=monitor['blind'],questions=100,responses=334,pairs=200,families=100)
    meta.update(m100=y,feedback=y,notes=monitor['notes'],review=digest(monitor))
    for key in ['discovery','cal','m100','feedback','validation','strict']:
        qs=read(INPUT/(key+'.json'))
        require(digest(qs)==meta[key]['digest'],'Panel drift')
        if key in ['cal','m100','validation']:
            require(digest(read(INPUT/'blind'/(key+'.json')))==meta[key]['blind'],'Blind drift')
    require(digest(read(INPUT/'evidence.json'))==meta['notes'],'Evidence drift')
    put(INPUT/'manifest.json',meta)
    # Seed only receipts from identical requests. Replay checks model, prompt, output, and evidence references.
    src=Q/'recheck/r001/judge'
    require((Q/'comparison.json').exists() and len(list(src.glob('*.json')))==334,'Complete previous-version check first')
    for path in src.glob('*.json'):
        put(ROOT/'runs/r001/m100/judge'/path.name,read(path))


if __name__=='__main__':
    build()
