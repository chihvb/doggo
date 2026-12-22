# Third-party notices

## Freefall

Parts of the keyboard and mouse layer (`win_input.py`, `human_guard.py`) and several ideas (instant commands, latency clocks, the setup check, line-by-line planning) follow [Freefall](https://github.com/walidboulanouar/freefall), used under the MIT License:

> MIT License
>
> Copyright (c) 2026 Freefall contributors
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

## Packages in the Windows app

The installed app contains Python and the packages it needs. The licence of each one is in the `licenses` folder next to `Doggo.exe`.

## Not included

The optional icon detector (`omniparser_bridge.py` can use OmniParser's `icon_detect` model, AGPL-3.0) is not part of this project or the app. Without it the program finds icons with its own method.
