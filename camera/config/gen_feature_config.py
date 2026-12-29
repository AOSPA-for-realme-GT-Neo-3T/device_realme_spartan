#!/usr/bin/env python3
"""Generate /odm/etc/camera/config/camera_unit_feature_config.protobuf for RMX3371 (spartan).

Schema extracted directly from OplusCamera 6.020.291 (classes32.dex STR[13],
camera_unit_feature_config.proto):

  message FeatureTable {
    repeated string str_pool = 1;
    CameraFeatureTable camera_feature_table = 2;
    CameraGroupFeatureTable camera_group_feature_table = 3;
    string version = 4;
  }
  message CameraFeatureTable {
    map<string, ModeFeatureTable> mode_feature_tables = 1;
  }
  message ModeFeatureTable {
    map<int32, CameraTypeFeatureTable> camera_type_feature_tables = 1; // key = str_pool idx
  }
  message CameraTypeFeatureTable {
    repeated Feature feature_list = 1;
  }
  message Feature {
    int32 feature_name_index = 1;
    int32 feature_key_name_index = 2;
    int32 feature_value_range_index = 3;
    int32 feature_default_Value_index = 4;
    int32 entry_type_index = 5;
    int32 feature_value_type_index = 6;
    bool group_conflict = 7;
    map<int32, ConflictFeatureList> conflict_map = 8;
  }
"""
import os
import struct
import sys


def enc_varint(n: int) -> bytes:
    if n < 0:
        n &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def enc_tag(field_num: int, wire_type: int) -> bytes:
    return enc_varint((field_num << 3) | wire_type)


def enc_int32(field_num: int, val: int) -> bytes:
    # Always write explicitly (safe in both proto2 and proto3 parsers).
    return enc_tag(field_num, 0) + enc_varint(val)


def enc_bool(field_num: int, val: bool) -> bytes:
    return enc_tag(field_num, 0) + (b"\x01" if val else b"\x00")


def enc_bytes(field_num: int, data: bytes) -> bytes:
    return enc_tag(field_num, 2) + enc_varint(len(data)) + data


def enc_str(field_num: int, s: str) -> bytes:
    return enc_bytes(field_num, s.encode("utf-8"))


class StrPool:
    def __init__(self):
        self.items = []
        self.index = {}
        self.intern("")  # index 0 = "" (matches all entry types in FeatureConfigureAdapter)

    def intern(self, s: str) -> int:
        if s not in self.index:
            self.index[s] = len(self.items)
            self.items.append(s)
        return self.index[s]


def build_feature_table(config: dict, version: str = "2026122803") -> bytes:
    pool = StrPool()
    mode_entries = bytearray()
    for mode_name, cam_types in config.items():
        ct_entries = bytearray()
        for cam_type, features in cam_types.items():
            ct_idx = pool.intern(cam_type)
            feat_list_buf = bytearray()
            seen_keys = set()
            for (fname, fkey, vrange, vdef, entry_type, vtype) in features:
                assert fkey not in seen_keys, f"Duplicate feature_key_name {fkey} in {mode_name}/{cam_type}"
                seen_keys.add(fkey)
                fbuf = (
                    enc_int32(1, pool.intern(fname))
                    + enc_int32(2, pool.intern(fkey))
                    + enc_int32(3, pool.intern(vrange))
                    + enc_int32(4, pool.intern(vdef))
                    + enc_int32(5, pool.intern(entry_type))
                    + enc_int32(6, pool.intern(vtype))
                    + enc_bool(7, False)
                )
                feat_list_buf += enc_bytes(1, fbuf)
            # map<int32, CameraTypeFeatureTable> entry: key=1, value=2
            ct_map_entry = enc_int32(1, ct_idx) + enc_bytes(2, bytes(feat_list_buf))
            ct_entries += enc_bytes(1, ct_map_entry)
        # map<string, ModeFeatureTable> entry: key=1, value=2
        mode_map_entry = enc_str(1, mode_name) + enc_bytes(2, bytes(ct_entries))
        mode_entries += enc_bytes(1, mode_map_entry)

    out = bytearray()
    for s in pool.items:
        out += enc_str(1, s)
    out += enc_bytes(2, bytes(mode_entries))
    out += enc_str(4, version)
    return bytes(out)


# --- Wire decoder self-test (matches CameraConfigure.initCameraFeatureTable) ---
def dec_varint(buf: bytes, pos: int):
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def dec_fields(buf: bytes):
    pos = 0
    out = []
    while pos < len(buf):
        tag, pos = dec_varint(buf, pos)
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            v, pos = dec_varint(buf, pos)
            out.append((fn, "v", v))
        elif wt == 2:
            ln, pos = dec_varint(buf, pos)
            out.append((fn, "b", buf[pos : pos + ln]))
            pos += ln
        else:
            raise ValueError(f"Unexpected wire type {wt} for field {fn}")
    return out


def verify_roundtrip(blob: bytes, expected: dict):
    str_pool = []
    cam_tbl = None
    version = ""
    for fn, wt, val in dec_fields(blob):
        if fn == 1:
            assert wt == "b"
            str_pool.append(val.decode("utf-8"))
        elif fn == 2:
            assert wt == "b"
            cam_tbl = val
        elif fn == 4:
            assert wt == "b"
            version = val.decode("utf-8")
    assert cam_tbl is not None
    assert str_pool[0] == ""
    valid_types = {"string", "byte", "integer", "int", "long", "short", "boolean", "float", "size"}
    parsed = {}
    for fn, wt, entry in dec_fields(cam_tbl):
        assert fn == 1 and wt == "b"
        mname, mval = None, None
        for k, w, x in dec_fields(entry):
            if k == 1:
                mname = x.decode("utf-8")
            elif k == 2:
                mval = x
        assert mname is not None and mval is not None
        parsed[mname] = {}
        for cfn, cwt, centry in dec_fields(mval):
            assert cfn == 1 and cwt == "b"
            ct_idx, ct_val = None, None
            for k, w, x in dec_fields(centry):
                if k == 1:
                    ct_idx = x
                elif k == 2:
                    ct_val = x
            assert ct_idx is not None and ct_val is not None
            ct_name = str_pool[ct_idx]
            feats = []
            for ffn, fwt, fbytes in dec_fields(ct_val):
                assert ffn == 1 and fwt == "b"
                fd = {}
                for k, w, x in dec_fields(fbytes):
                    fd[k] = x
                vt = str_pool[fd[6]]
                assert vt.lower() in valid_types, f"Invalid value type: {vt}"
                feats.append((
                    str_pool[fd[1]],
                    str_pool[fd[2]],
                    str_pool[fd[3]],
                    str_pool[fd[4]],
                    str_pool[fd[5]],
                    vt,
                ))
            parsed[mname][ct_name] = feats
    assert parsed == expected, "Round-trip mismatch!"
    total_feats = sum(len(v) for m in parsed.values() for v in m.values())
    print(f"OK: version={version}, bytes={len(blob)}, str_pool={len(str_pool)}, modes={len(parsed)}, total_entries={total_feats}")


# Feature tuples:
#   (feature_name, feature_key_name, value_range, default_value, entry_type, value_type)
#
# feature_name MUST match Ln7/a0;->b() in OplusCamera-proto.apk verbatim.
# entry_type="" matches ALL launch entry types in FeatureConfigureAdapter.
def f_focus():
    return ("com.oplus.camera.feature.focus_exposure", "com.oplus.camera.feature.focus_exposure", "on", "on", "", "String")

def f_ratio():
    return ("com.oplus.camera.feature.frame_ratio", "pref_camera_photo_ratio_key", "standard,full,16_9,square", "standard", "", "String")

def f_video_size(rng="video_size_1080p,video_size_720p"):
    return ("com.oplus.camera.feature.video_size", "pref_video_size_key", rng, "video_size_1080p", "", "String")

VIDEO_REAR = "video_size_4kuhd,video_size_1080p,video_size_720p"

def f_fps(sdk="video_30fps,video_60fps,video_120fps", menu="30,60,120"):
    # The first entry is what the camera library checks, the second is the menu.
    return [("com.oplus.configure.video.fps", "com.oplus.configure.video.fps", sdk, "video_30fps", "", "String"),
            ("com.oplus.configure.video.fps", "pref_video_fps_key", menu, "30", "", "String")]

def f_slow(sdk="video_120fps", menu="120"):
    # Size and rate of slow motion; the last two are the menu.
    return [("com.oplus.configure.video.fps", "com.oplus.configure.video.fps", sdk, "video_120fps", "", "String"),
            ("com.oplus.configure.video.fps", "pref_slow_video_rear_fps_v2_key", menu, "120", "", "String"),
            ("com.oplus.camera.feature.video_size", "pref_slow_video_size_key", "video_size_1080p,video_size_720p", "video_size_1080p", "", "String")]

def f_flash(rng="off,auto,on,torch"):
    return ("com.oplus.preview.flash.mode", "pref_camera_flashmode_key", rng, "off", "", "String")

def f_assist():
    return ("com.oplus.camera.feature.assist_view", "com.oplus.camera.feature.assist_view", "on", "on", "", "String")

def f_raw():
    return ("com.oplus.camera.feature.raw", "com.oplus.camera.feature.raw", "off,on", "off", "", "String")

def f_capture_params():
    return ("com.oplus.camera.feature.capture_params", "com.oplus.camera.feature.capture_params", "on", "on", "", "String")

def f_macro():
    return ("com.oplus.camera.feature.macro", "pref_macro_switch", "off,on", "off", "", "String")

# com.oplus.camera.feature.portrait.blur is left out on purpose: the app has no
# blur engine without the Oplus libraries, so the blur control would do nothing.

def z(rng: str):
    # Use empty entry_type so zoom works in every launch mode (main menu, intent, quick launch).
    return ("com.oplus.camera.feature.zoom", "com.oplus.camera.feature.zoom", rng, "1.0", "", "Float")


CONFIG = {
    "photo_mode": {
        "rear_sat":   [z("[0.6~8.0]"), f_focus(), f_ratio(), f_flash("off,auto,on,torch"), f_assist()],
        "rear_main":  [z("[1.0~8.0]"), f_focus(), f_ratio(), f_flash("off,auto,on,torch"), f_assist()],
        "rear_wide":  [z("[1.0~4.0]"), f_focus(), f_ratio(), f_flash("off,auto,on,torch"), f_assist()],
        "rear_macro": [z("[1.0~2.0]"), f_focus(), f_ratio(), f_flash("off,auto,on,torch"), f_assist(), f_macro()],
        "front_main": [z("[1.0~2.0]"), f_focus(), f_ratio(), f_assist()],
    },
    "video_mode": {
        "rear_sat":   [z("[0.6~8.0]"), f_focus(), f_video_size(VIDEO_REAR), *f_fps(), f_flash("off,torch"), f_assist()],
        "rear_main":  [z("[1.0~8.0]"), f_focus(), f_video_size(VIDEO_REAR), *f_fps(), f_flash("off,torch"), f_assist()],
        "rear_wide":  [z("[1.0~4.0]"), f_focus(), f_video_size(), *f_fps("video_30fps", "30"), f_flash("off,torch"), f_assist()],
        "front_main": [z("[1.0~2.0]"), f_focus(), f_video_size(), *f_fps("video_30fps", "30"), f_assist()],
    },
    "slowvideo_mode": {
        "rear_main":  [z("[1.0~8.0]"), f_focus(), *f_slow(), f_flash("off,torch"), f_assist()],
    },
    "fastvideo_mode": {
        "rear_main":  [z("[1.0~8.0]"), f_focus(), f_flash("off,torch"), f_assist()],
        "front_main": [z("[1.0~2.0]"), f_focus(), f_assist()],
    },
    "professional_mode": {
        "rear_sat":   [z("[0.6~8.0]"), f_focus(), f_ratio(), f_flash("off,auto,on,torch"), f_raw(), f_capture_params(), f_assist()],
        "rear_main":  [z("[1.0~8.0]"), f_focus(), f_ratio(), f_flash("off,auto,on,torch"), f_raw(), f_capture_params(), f_assist()],
        "rear_wide":  [z("[1.0~4.0]"), f_focus(), f_ratio(), f_flash("off,auto,on,torch"), f_raw(), f_capture_params(), f_assist()],
    },
    "portrait_mode": {
        "rear_sat":   [z("[1.0~2.0]"), f_focus(), f_ratio(), f_flash("off,auto,on,torch"), f_assist()],
        "rear_main":  [z("[1.0~2.0]"), f_focus(), f_ratio(), f_flash("off,auto,on,torch"), f_assist()],
        "rear_macro": [z("[1.0~2.0]"), f_focus(), f_ratio(), f_assist()],
        "front_main": [z("[1.0~2.0]"), f_focus(), f_ratio(), f_assist()],
    },
    "macro_mode": {
        "rear_macro": [z("[1.0~2.0]"), f_focus(), f_ratio(), f_flash("off,auto,on,torch"), f_macro(), f_assist()],
    },
}


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "camera_unit_feature_config.protobuf"
    )
    blob = build_feature_table(CONFIG)
    verify_roundtrip(blob, CONFIG)
    with open(out_path, "wb") as f:
        f.write(blob)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
