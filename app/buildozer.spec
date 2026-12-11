[app]
title = Signature Verifier
package.name = sigverifier
package.domain = org.deeplearning.bonus

source.dir = .
source.include_exts = py,png,jpg,kv,atlas,tflite
icon.filename = %(source.dir)s/Logo.png
source.exclude_dirs = tests,bin,.git,.buildozer,__pycache__
source.exclude_patterns = *.ipynb,*.h5

version = 0.1

# python-for-android recipes required by MobileApp.py
requirements = python3,kivy,numpy,opencv,tflite-runtime,plyer,pillow

# Main screen starts in portrait; DrawScreen switches dynamically to landscape
orientation = portrait
fullscreen = 0

android.permissions = CAMERA,READ_EXTERNAL_STORAGE,WRITE_EXTERNAL_STORAGE,READ_MEDIA_IMAGES
android.api = 33
android.minapi = 24
android.archs = arm64-v8a,armeabi-v7a
android.allow_backup = True
android.accept_sdk_license = True

[buildozer]
log_level = 2
warn_on_root = 1
build_dir = /home/omara/.buildozer_sigverifier
