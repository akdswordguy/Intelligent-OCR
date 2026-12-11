# History rewrite, 2026-12-11

The git history of this repository was rewritten on 2026-12-11 to remove
dataset images that had been committed in error. **Every commit hash in this
repository changed.** This note records why, and maps the hashes that other
files refer to.

## What was removed, and why

Commit `27e55bc0` ("processed_data added", 2026-08-25) committed
`processed_dataset/` - 13,353 IAM-derived line-crop images plus four split
CSVs, 1.2 GB. Later commits deleted the directory, but deleting a file does
not remove it from history: every clone still carried all 1.2 GB.

Two reasons it had to go. The IAM Handwriting Database is licensed for
non-commercial research use and **may not be redistributed**, so those blobs
must never reach a public remote. And 1.2 GB of history is past what GitHub
is willing to serve comfortably.

The rewrite used `git filter-repo --invert-paths --path processed_dataset`.
Only that one path was stripped; `processed_dataset/` was the only
non-code path ever committed, verified before the rewrite by scanning every
path ever added across every ref.

### A second, larger problem, fixed at the same time

`.git` was 5.7 GB, but only 1.22 GB of that was reachable from any branch.
The other 4.5 GB sat under four `refs/codex/turn-diffs/*` refs: whole-
working-tree snapshots written by Codex CLI, which included the **entire raw
IAM archive** (4,411 MB, 1,540 files) and 104 MB of `outputs/debug/` PNGs.

Those refs were local only - an ordinary `git push <branch>` never sends them
- but `git push --mirror` would have pushed the complete raw IAM dataset. They
were deleted before the rewrite. `.git` is now 631 KB.

## Hash mapping

One hash is referenced by other files in this project:

| Old | New | Commit |
| --- | --- | --- |
| `1053952b` | `883ac0e5` | Seal school_notebooks test too, and carry it in the final test run |

That is the commit the sealed test run names as its frozen configuration. It
appears in `CLAUDE.md`, `docs/IMPROVEMENT_PLAN.md`, `docs/REAL_WORLD_PLAN.md`
and inside three `run_manifest.json` / `comparison.json` files under
`outputs/evaluation/final_test_20261211*/`.

**The evaluation manifests were deliberately not edited.** They are the record
of a run that happened, written by the evaluator at the time; rewriting their
contents after the fact would make them a worse record, not a better one. The
hash they name is correct for the history as it stood when they were written.
Resolve it through this table.

Branch and tag tips after the rewrite:

| Ref | Old | New |
| --- | --- | --- |
| `Train-Data` | `fba89da4` | `806649aa` |
| `main` | `043756e7` | `16d5914a` |
| `v0.9-model-release` | points at `fba89da4` | points at `806649aa` |

Content was not touched. The tree at `HEAD` after the rewrite is byte-identical
to the tree before it - same SHA, `7f60535f` - and all 379 unit tests pass.
52 commits in, 52 commits out.

## Recovering a pre-rewrite hash

A full copy of the old `.git` was taken before the rewrite:

```
Intelligent-OCR-backup-20261211/
  git-backup/                        the complete pre-rewrite .git (5.7 GB)
  commit-map-20261211.txt            the full old -> new map, all 52 commits
  refs-before.txt                    every ref, including the four codex refs
  train-data-commits-before.txt      the 52 old hashes with subjects
  uncommitted-before-rewrite.patch   a working-tree change filter-repo reset
```

That backup still contains the IAM images. It is a local recovery copy: do not
push from it, archive it to anywhere shared, or make it public. Once you are
satisfied the rewritten history is good, delete it.

## The full map

Every commit, old to new, oldest first:

```
042bf45603c69bb04cb162f60e4490b9759b33fb 6ef4dadac7fc5cd536fa8722fc71d337ff112281
043756e7fafe23435a2663f656eea3b5c1e46edc 16d5914ae36a9fe795a70755d0ee39ffbba3cd7e
05f32a26c4c582812a7842799d3a6c65081815c0 d1c1d1e3105ca8882b392e3dc3c2bd7c0b9e82b4
07995f4a0ba9ed125f5142b42ec4d43dae899648 13acc04cc16446c01ee2a5843c37b17c4f8e2c21
092bd5d94d9c0a69e6dcda6daf2da8a318bf6fab 2fc4aece00ad273e261d56c8ee3f56b3028300a0
095ed03a0f1020aa7c7c14d40d31b935fca3fedd 3a232c43e893b57eeb88758c0b937783fb3a37d6
0b54c18970a2af41159af5295d0d1f1ffaefa88a a2ec7a9680db2206f6d4bbb6aa804f1d5c0fbebb
0e9b135870a3f43a033248bb0184281abcd0883e 7c671960e8b470669e153e262ed7c6c886ea18ab
1053952b28182212501d0fb0c6298af2e18aad5a 883ac0e5e7df33cf976e4495ea71b02342695873
267b6b7bf73ae70b999b1b3f421f16ab42d9a55f 0d737e502993fa1ab3becff1202623a73c6e56eb
27e55bc0a0faa118249110e427a02352f93622c9 6ca18c2e39eb20394c707f83b0f7396067799cb4
2b41b7c62c2d90e3b75d6040abf9bf747ac3bb1a 24fb5a4632c5e3481697d00e846131e6ce142d3a
31842328cfce92b7cfc6c52d7de99be58e2752ac 3812453d8567f09bb95e850b1e425f950b88095d
3252770c39ea87129c21241369153d836ee09be6 84acab316eb419715510d7d877c511fb43f60b69
3d5f8af91d3f2365d416abb7018f407831c2c8f0 b7f87d2b4aeee8ae04bbaf4cd0ca68bdb816162c
479f1aa950b72ea3c512e80e6cfe3f27e8e73da7 0d0a185fdb2441d3cf755634cee39431692ee140
542194986a0db7facaf83942282375cbed2203aa 165fe6cde3e686355b5c9d232f04786e95f4613e
5a64f678f6b451b3f781c659bf05f1ee25dd48b3 0e8cb908e50b78745107759744a1a9d968ea69e6
5dfb1469a14c56551f61ecae4178512c4e325c67 c8bca04f1e1fbbc428ac65e6bb36a31eceb8470f
5e726cda40e8ce2e57cfc9a574ceb693bcc95872 157f896fad67cecee293c87bc3a4d4cd555ea609
697720f532aa65f6e5cb7517ddff0f66e9a3a6bc 057b3401fff6fb7ec9e74ae96230840754c36489
6d93d2e0a757932ac53e21d6dba3fe0ee2604117 808bcf4b83da6908b699cb463612567a8bb55fe3
6e1f012471103cccad3df9e6774e0ec675c8535e 36547f73a7b2f282a19e241c07f56bb52916a5ae
747018d620eb33cbf329db3f6521ac3056e73be2 d612ff4dc2c68697f44f0e64bed9ddd7eb608e4c
75776f76f7241afe11417f91ca495355741f4b97 a13ed207567b66e1271b5676d34ab3d8b0cb6077
7975e84a226e0a1131dd59cad62757564d6a7039 43960a707160cfc8b81750050325b253c29f291d
7aca49323df4daea1fa5e6fef5519aa808353d64 76de4dbeb5358a43f2962b3d4b5ad9d2b59841bb
7c7c526becf084c3338d43a32c3f79313ad9d877 383c4698aa4b3810b9f8a63d19aa7456e4ee3731
83171a4e6f2217dc84fa08bb7529b6b331518451 97413b69c91160cc64411d81df8a6a83f8f512a2
881f378f34596cd0d5a0c7ee77d4dee9e0913223 3b840247253819ed7560acef08350960d771b639
8abe4969526d1ca57bdd5b023ca7e45bb6e74fb8 a67abd90801dd28f79dd0b40fc0adb464fd5220e
8ec2ff9cc6b15de8f7bf10f6f936e5f0a5b5ed9c d5f60f61601e34e825bbbf690dd0240c9cb5cb5f
9dbc96234692a3cafe5d1d842d2c4478ce0bef79 c970879df28f2f6f5c393eded3cddf616a301a16
a687526b85b41b0c0e62e3ca42af61ad7474f215 096887965281cd86910a45a483d3aeb6e1dafe38
ac629aec9a6da7c42811923b4c8ac49b75319548 68e12b7b1ced7bf61d251fb19337a7a135539a81
adce21ee9ec264478233b31d7af65f1f54edc4f8 b84688a52e40a3a1b6e0c682b83e448f0294ac4e
af4c599739fb4417a95135b08e381b936f037876 4b65be2a55c923cb7807c6935c5ccb3ad0747455
b52f4c3cd2100cffa2d36b1ba61710c14ac3e9e3 53a6abad2666add78af7eff7e45414a041e0008e
bb14d2f7daca2676318bbc02132ef00e9f2b4748 884371fd1c990e6b7c234b06e40ac70cdd44b9c2
bd20637368fd7b4b8baedeb9be480496503aa088 3468f5765448c1e20e112fc55a65bb302ec7816e
ce695f63dc5daefe7835eda6f6d7bd69ad73e174 c08a55d9cfd11792353cba29042f8db74f53e43e
d8c93e0b2e122069e2e789a1d20f6dd94968d4e1 34f3e16326d868b76fe69b798a411c1239053fbf
ddc9c76144ccd689f8351fd7f0ef397b722c03f8 dc6e2ad5dda5a8a2865888059e5ff6d15c29dd24
de8ce87f91f44570abcd14312d489c34a4f8ccbf 02c945f4f671c3a5a6dd0bb3626dd315a640961b
e35ad60fb4b3fc2ad5cdb7a20a7b070989f6af95 6a9eaca233351e2891767c1189f6d6a7957213dd
eeb9972e6a6c4f55bfc6b6db4cd9b52b41805d13 364f260ce1bc92a1643d3398b03a5075a048649d
ef255f22774c172a39e6e99c1af31cd191af7942 e8ffcf621e5af3a6e00d755a802bd637e894776f
f266adf3da311586c12c565e011dde2b46918679 9384c8ae17d608f53ef93a6ff1827f0112df599a
f8b8e2d127c20dd2f3dd20f3f2a08baf5b3433db b00df60a5be7ca8a97e3e6470c0518af28c3f014
fba89da4f9093bdde4cd722b61b01cc5ec6db9a7 806649aaa0bcaeed2d10aa8c2ae0af15df5ad19d
fc9c9d294fbf8d95330ed7d941324aa03665caab 7c947b2fc50c3eb29ecd8386b975a5188594b5a5
fe75b450389172fe90343cc6b97c2d64fb5ff485 1184dce87d24cd3d47d3802f88cda0b5d54be7a1
```
