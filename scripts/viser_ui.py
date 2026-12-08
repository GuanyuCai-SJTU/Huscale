"""Small compatibility layer for Viser 1.0.30 and 1.1.x.

Labels are translated only at the UI boundary. Callbacks and saved projects
continue to use the original option IDs and project data.
"""

from dataclasses import replace
from functools import wraps
from inspect import signature
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import traceback


_LOCALE_FILE = Path(__file__).with_name('viser_zh_en.tsv')
_PAIRS = dict(line.split('\t', 1) for line in _LOCALE_FILE.read_text(encoding='utf-8').splitlines()
              if line and not line.startswith('#'))
_PAIRS = {source.replace('\\n', '\n'): target.replace('\\n', '\n') for source, target in _PAIRS.items()}
_PHRASES = re.compile('|'.join(
    r'(?<![\u4e00-\u9fff])' + re.escape(text) + r'(?![\u4e00-\u9fff])' if len(text) < 3
    else re.escape(text) for text in sorted(_PAIRS, key=len, reverse=True)))


def translate(text, language):
    if language != 'en' or not isinstance(text, str):
        return text
    if text in _PAIRS:
        return _PAIRS[text]
    # Leave object names, paths and command examples inside Markdown code intact.
    parts = re.split(r'(```[\s\S]*?```|`[^`\n]+`)', text)
    return ''.join(part if index % 2 else _PHRASES.sub(lambda m: _PAIRS[m[0]], part)
                   for index, part in enumerate(parts))


class _Control:
    def __init__(self, ui, raw, strings, options=None):
        self.__dict__.update(_ui=ui, _raw=raw, _strings=strings, _options=options)
        self.__dict__['_encoded'] = self._make_labels(options)

    def _make_labels(self, options):
        labels = {}
        for option in options or ():
            label = self._ui.text(option)
            if label in labels.values() and option not in labels:
                label = f'{label} ({option})'
            labels[option] = label
        return labels

    def refresh(self):
        for name, value in self._strings.items():
            setattr(self._raw, name, self._ui.text(value))
        if self._options is not None:
            value = self.value
            self.__dict__['_encoded'] = self._make_labels(self._options)
            self._raw.options = tuple(self._encoded.values())
            self._raw.value = self._encoded.get(value, next(iter(self._encoded.values())))

    def __getattr__(self, name):
        if name == 'options' and self._options is not None:
            return self._options
        if name == 'value' and self._options is not None:
            value = self._raw.value
            return next((key for key, label in self._encoded.items() if label == value), value)
        if name in self._strings:
            return self._strings[name]
        if name in {'on_update', 'on_click'}:
            original = getattr(self._raw, name)

            def register(callback):
                @wraps(callback)
                def receive(event):
                    if self._ui.refreshing:
                        return
                    try:
                        if self._options is not None:
                            event = replace(event, target=self)
                        return callback(event)
                    except Exception as exc:
                        traceback.print_exc()
                        self._ui.error.content = str(exc)
                original(receive)
                return callback
            return register
        return getattr(self._raw, name)

    def __setattr__(self, name, value):
        if name == 'options' and self._options is not None:
            keep = self.value
            self.__dict__['_options'] = tuple(value)
            self.__dict__['_encoded'] = self._make_labels(self._options)
            self._raw.options = tuple(self._encoded.values())
            if keep in self._encoded:
                self.value = keep
        elif name == 'value' and self._options is not None:
            self._raw.value = self._encoded.get(value, value)
        elif name in {'label', 'hint', 'content'}:
            self._strings[name] = value
            setattr(self._raw, name, self._ui.text(value))
        else:
            setattr(self._raw, name, value)

    def __enter__(self):
        self._raw.__enter__()
        return self

    def __exit__(self, *exc):
        return self._raw.__exit__(*exc)


class LocalizedGui:
    def __init__(self, server, language=None):
        self.server = server
        self.raw = server.gui
        self.language = language or os.environ.get('HUSCALE_VISER_LANG', 'en')
        self.controls = []
        self.refreshing = False
        self._header()

    def _header(self):
        picker = self.raw.add_dropdown('Language / 语言', ('English', '中文'),
                                       initial_value='中文' if self.language == 'zh' else 'English')
        self.error = self.add_markdown('')

        @picker.on_update
        def switch(event):
            if event.client is not None:
                self.set_language('zh' if picker.value == '中文' else 'en')

    def text(self, text):
        return translate(text, self.language)

    def set_language(self, language):
        if language == self.language:
            return
        self.language = language
        self.refreshing = True
        try:
            with self.server.atomic():
                for control in tuple(self.controls):
                    if not getattr(getattr(control._raw, '_impl', None), 'removed', False):
                        control.refresh()
        finally:
            self.refreshing = False

    def reset(self):
        self.raw.reset()
        self.controls.clear()
        self._header()

    def __getattr__(self, name):
        raw_method = getattr(self.raw, name)
        if not name.startswith('add_'):
            return raw_method

        def add(*args, **kwargs):
            if name not in {'add_markdown', 'add_button', 'add_checkbox', 'add_dropdown',
                            'add_folder', 'add_number', 'add_slider', 'add_text',
                            'add_vector2', 'add_vector3'}:
                return raw_method(*args, **kwargs)
            bound = signature(raw_method).bind(*args, **kwargs)
            params = bound.arguments
            strings = {k: params[k] for k in ('label', 'content', 'hint') if k in params}
            for key, value in strings.items():
                params[key] = self.text(value)
            options = None
            if name == 'add_dropdown':
                options = tuple(params['options'])
                temp = _Control(self, None, {}, options)
                params['options'] = tuple(temp._encoded.values())
                if 'initial_value' in params:
                    params['initial_value'] = temp._encoded.get(params['initial_value'], params['initial_value'])
            handle = _Control(self, raw_method(*bound.args, **bound.kwargs), strings, options)
            self.controls.append(handle)
            return handle
        return add


def check_port(host, port):
    """Do not silently move to a different port when a previous instance is open."""
    try:
        with socket.socket() as sock:
            sock.bind((host, port))
    except OSError as error:
        raise RuntimeError(f'{host}:{port} is unavailable. Pick another --port or stop the previous editor.') from error


def bounded_output(process, timeout):
    """Kill only the process group created for this preview if time expires."""
    try:
        stdout, stderr = process.communicate(timeout=timeout)
        return stdout, stderr, False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            stdout, stderr = process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = process.communicate()
        return stdout, stderr, True
