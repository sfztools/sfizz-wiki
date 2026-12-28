The releases of [sfizz] and [sfizz-plugins] are tags of their `main` branch.
Pushing a tag is enough: the CI builds the packages and publishes the release.

The process is as follows, in a clean clone of the repository:

1. Update the versions with a pull request, where they need to be. This can include
    - The CMake version number in `./CMakeLists.txt`. The CI refuses to publish
      a tag which doesn't match it.
    - The LV2 version numbers in `./plugins/lv2/CMakeLists.txt` of sfizz-plugins,
      if there were changes to the LV2 ports or to options that affect the ABI
      of the plugin (not the library!)
    - The commit of the library in `./cmake/SfizzPluginsDeps.cmake` of sfizz-plugins
    - The title of the "Unreleased" section in `./CHANGELOG.md`
    - Check for missing or wrong `@since` version numbers in the Doxygen comments
      of the library. It's possible to use e.g. `git diff x.y.z HEAD -- src/sfizz.h`
      to compare the public API files.
2. Once it is merged, tag `main`; use the version number as a tag message
```bash
git checkout main
git pull
git tag -a x.y.z -m x.y.z
git push origin x.y.z
```
3. Let CI run. It checks that the tag is on `main`, builds and tests everything,
   then publishes the release.
4. In case of deployment problems, correct things that need to be on `main`.
   The releases of sfizz can't be changed once they are published, and the name of
   their tag can't be used again: use a new version number.
5. Once the release is made, increment the version number to distinguish
   this new release from the future development builds.

To try the process before a release, use a tag with a suffix such as `x.y.z-rc1`.
It publishes a prerelease. The version in `./CMakeLists.txt` stays `x.y.z`.

Release the library first if the plugins need its new version.

from [LV2 documentation](http://lv2plug.in/ns/lv2core#microVersion):
> if a change is made in the development version in source control,
  the micro version MUST be incremented (to an odd number) to distinguish
  this modified version from the previous release.


[sfizz]:         https://github.com/sfztools/sfizz/
[sfizz-plugins]: https://github.com/sfztools/sfizz-plugins/
