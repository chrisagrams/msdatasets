# Changelog

## [0.2.1](https://github.com/chrisagrams/msdatasets/compare/v0.2.0...v0.2.1) (2026-12-07)


### Bug Fixes

* update an existing dataset's name, description and card from the client ([#60](https://github.com/chrisagrams/msdatasets/issues/60)) ([18ccd51](https://github.com/chrisagrams/msdatasets/commit/18ccd514c9c14f065d228bc5faa4c7794490721c))


### Dependencies

* bump the ms-packages group with 2 updates ([#57](https://github.com/chrisagrams/msdatasets/issues/57)) ([a711894](https://github.com/chrisagrams/msdatasets/commit/a71189446b2f7ce1001bad1032d9f6b8859e3431))
* bump zensical from 0.1.4 to 0.1.5 in the production-dependencies group ([#58](https://github.com/chrisagrams/msdatasets/issues/58)) ([5c2ccd3](https://github.com/chrisagrams/msdatasets/commit/5c2ccd3e4b39ab27cfb9e7c4700ae98618b14ef3))

## [0.2.0](https://github.com/chrisagrams/msdatasets/compare/v0.1.3...v0.2.0) (2026-12-03)


### Features

* add --version / -V to the CLI ([#46](https://github.com/chrisagrams/msdatasets/issues/46)) ([bcdeedf](https://github.com/chrisagrams/msdatasets/commit/bcdeedf54022df8df7dceac7cbc04d5151d2f67a))
* add async variants of the download API ([#51](https://github.com/chrisagrams/msdatasets/issues/51)) ([054d5dc](https://github.com/chrisagrams/msdatasets/commit/054d5dcb02f1ce1717a50e7c52f2be7896c1a8ca))
* create the target dataset on upload with create=True / --create ([#43](https://github.com/chrisagrams/msdatasets/issues/43)) ([e547426](https://github.com/chrisagrams/msdatasets/commit/e54742633e195da44da208b589c003ef8d11e2bc))
* download datasets by name and revision from the /api/v1 server routes ([#41](https://github.com/chrisagrams/msdatasets/issues/41)) ([078319e](https://github.com/chrisagrams/msdatasets/commit/078319ec3569f7ebf170a56c48a612ad26ec63d5))
* list parts and members with msdatasets ls, pick members with --member ([#49](https://github.com/chrisagrams/msdatasets/issues/49)) ([0e341bd](https://github.com/chrisagrams/msdatasets/commit/0e341bd8f4d579bd802d620c0eb44be24b1099f9))
* upload datasets with upload_dataset and msdatasets upload ([#42](https://github.com/chrisagrams/msdatasets/issues/42)) ([8dadea8](https://github.com/chrisagrams/msdatasets/commit/8dadea831da494946d4f8d85e100cfeff8f24562))


### Bug Fixes

* download whole-archive parts without extracting ([#48](https://github.com/chrisagrams/msdatasets/issues/48)) ([8298ae8](https://github.com/chrisagrams/msdatasets/commit/8298ae8c4c7d854ac803cbf6dffb314e03ea370b))
* finish the import progress bar for already-imported files ([#53](https://github.com/chrisagrams/msdatasets/issues/53)) ([4dc2057](https://github.com/chrisagrams/msdatasets/commit/4dc2057b35a63ec9126073377d57b9a98f177a55))


### Dependencies

* bump huggingface-hub from 1.14.0 to 2.3.0 ([#24](https://github.com/chrisagrams/msdatasets/issues/24)) ([b946e8e](https://github.com/chrisagrams/msdatasets/commit/b946e8e597cf7c5c4b64e510e7e7c625f2318659))
* bump mscompress to 1.2.3 and mstransfer to 0.3.0 ([6d00670](https://github.com/chrisagrams/msdatasets/commit/6d006708e81a7097a11151da9564c67ae58c80e5))
* bump rich from 14.3.2 to 15.0.0 ([#23](https://github.com/chrisagrams/msdatasets/issues/23)) ([cd151fd](https://github.com/chrisagrams/msdatasets/commit/cd151fd97d1d1308a5aadb629c5a1c4620cf5350))
* bump the production-dependencies group across 1 directory with 4 updates ([#35](https://github.com/chrisagrams/msdatasets/issues/35)) ([305b31d](https://github.com/chrisagrams/msdatasets/commit/305b31d0a36d1210dd314899a0fef263135a81ef))
* bump the production-dependencies group across 1 directory with 5 updates ([#40](https://github.com/chrisagrams/msdatasets/issues/40)) ([f2d428e](https://github.com/chrisagrams/msdatasets/commit/f2d428e9f90cae7942b3f457c293c13f43521272))
* bump the production-dependencies group with 3 updates ([#22](https://github.com/chrisagrams/msdatasets/issues/22)) ([496c0d1](https://github.com/chrisagrams/msdatasets/commit/496c0d1c4d8f2f3838f49a109f213f058113b364))
