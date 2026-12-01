#!/usr/bin/env python3
"""Build illustration layers and render a live wallpaper."""

import argparse
from pathlib import Path

from characters import bianca
from engine.layers import write_image
from engine.render import encode

CHARACTERS = {'bianca': bianca}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--character', default='bianca', choices=CHARACTERS, help='illustration to render')
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('build', help='recreate the editable cutout PNGs from rig.svg')
    export = actions.add_parser('encode', help='export the wallpaper loop as MP4')
    export.add_argument('destination', type=Path)
    export.add_argument('--preview', action='store_true')
    still = actions.add_parser('frame', help='export one pose as PNG')
    still.add_argument('time', type=float)
    still.add_argument('destination', type=Path)
    args = parser.parse_args()
    character = CHARACTERS[args.character]
    if args.action == 'build':
        character.build_layers()
    elif args.action == 'encode':
        encode(character.Animation(), args.destination, args.preview)
    else:
        write_image(args.destination, character.Animation().frame(args.time))


if __name__ == '__main__':
    main()
