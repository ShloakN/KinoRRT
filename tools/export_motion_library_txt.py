'''
Dump a motion library .pkl file to a human-readable text file for inspection.

Usage:
    python tools/export_motion_library_txt.py [library.pkl] [output.txt]
'''
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
load_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'motion_libraries', 'motion_library.pkl')
save_file = sys.argv[2] if len(sys.argv) > 2 else 'Text_Motion_Library.txt'

with open(load_file, 'rb') as reader:
    lib = pickle.load(reader)
    with open(save_file, 'w') as write_to:
        write_to.write(str(lib))
print(f"Wrote {len(lib)} primitives from '{load_file}' to '{save_file}'")
