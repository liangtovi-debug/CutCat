"""Isolated, muted public music page renderer. No browser profile is shared."""
from __future__ import annotations

import json
import os
import sys

from .audio_douyin import _ID, public_track
from .audio_links import AudioImportError

# Inspect only a public music_info payload already used to display this music
# page. Do not call private endpoints, inspect headers/cookies or select anything
# from the list of related videos. Keep identifiers as strings, not JS numbers.
_MUSIC = r"""
(() => {
  const id=location.pathname.match(/^\/music\/([0-9]{10,22})\/?$/)?.[1];
  if (!id || location.origin!=='https://www.douyin.com') return;
  const send=XMLHttpRequest.prototype.send;
  XMLHttpRequest.prototype.send=function(...args) {
    this.addEventListener('load', function() {
      try {
        if (this.status!==200 || !['','text','json'].includes(this.responseType)) return;
        const origin=new URL(this.responseURL);
        if (origin.protocol!=='https:' || !origin.hostname.endsWith('.douyin.com')) return;
        let body=this.response;
        if (typeof body==='string') {
          if (body.length>2097152 || !body.includes('music_info')) return;
          body=JSON.parse(body);
        }
        const m=body?.music_info||body?.data?.music_info;
        if (!m || (m.id_str||m.mid)!==id) return;
        const item={};
        for (const key of ['mid','id_str','duration','audition_duration','title','author',
            'status','music_status','is_restricted','prevent_download','mute_share',
            'prevent_item_download_status','is_audio_url_with_cookie','is_video_self_see',
            'offline_desc']) item[key]=m[key];
        item.urls=(m.play_url?.url_list||[]).slice(0,3);
        const text=JSON.stringify(item);
        if (text.length<=32000) window.__cutcatPublicTrack=text;
      } catch {}
    }, {once:true});
    return send.apply(this,args);
  };
})();
"""


def _respond(result: bytes) -> bool:
    # PyInstaller --windowed has no sys.stdout even with a redirected pipe.
    if os.name=='nt':
        import ctypes as ct
        from ctypes import wintypes as w
        kernel=ct.WinDLL('kernel32',use_last_error=True)
        kernel.GetStdHandle.argtypes=[w.DWORD]
        kernel.GetStdHandle.restype=w.HANDLE
        kernel.GetFileType.argtypes=[w.HANDLE]
        kernel.GetFileType.restype=w.DWORD
        kernel.WriteFile.argtypes=[w.HANDLE,ct.c_char_p,w.DWORD,ct.POINTER(w.DWORD),w.LPVOID]
        kernel.WriteFile.restype=w.BOOL
        handle=kernel.GetStdHandle(-11)
        if not handle or kernel.GetFileType(handle)!=3:  # FILE_TYPE_PIPE
            return False
        written=w.DWORD()
        return bool(kernel.WriteFile(handle,result,len(result),ct.byref(written),None)
                    and written.value==len(result))
    import stat
    return stat.S_ISFIFO(os.fstat(1).st_mode) and os.write(1,result)==len(result)


def _render(identity):
    from PySide6.QtCore import QTimer,QUrl
    from PySide6.QtWidgets import QApplication
    from PySide6.QtWebEngineCore import (
        QWebEnginePage,QWebEngineProfile,QWebEngineScript,QWebEngineSettings,
        QWebEngineUrlRequestInfo,QWebEngineUrlRequestInterceptor,
    )
    app=QApplication([sys.executable])
    path='/music/'+identity

    class Page(QWebEnginePage):
        def javaScriptConsoleMessage(self,*args):
            pass

        def acceptNavigationRequest(self,url,kind,main):
            return (main and url.scheme()=='https' and url.host()=='www.douyin.com'
                    and url.port(443)==443 and url.path().rstrip('/')==path)

        def chooseFiles(self,*args):
            return []

    class Resources(QWebEngineUrlRequestInterceptor):
        def interceptRequest(self,info):
            url=info.requestUrl()
            kind=QWebEngineUrlRequestInfo.ResourceType
            if (info.resourceType() in (kind.ResourceTypeMedia,kind.ResourceTypeSubFrame)
                    or url.scheme() not in ('https','data','blob')
                    or (url.scheme()=='https' and (url.port(443)!=443 or not url.host().endswith(
                        ('.douyin.com','.douyinstatic.com','.bytegoofy.com','.byted-static.com',
                         '.bytedance.com','.bytescm.com','.byteimg.com','.douyincdn.com'))))):
                info.block(True)

    profile=QWebEngineProfile(app)
    if not profile.isOffTheRecord():
        return 1
    profile.setHttpAcceptLanguage('zh-CN,zh;q=0.9')
    profile.downloadRequested.connect(lambda item:item.cancel())
    guard=Resources(profile)
    profile.setUrlRequestInterceptor(guard)
    page=Page(profile,profile)
    page.setAudioMuted(True)
    attr=QWebEngineSettings.WebAttribute
    for option in (attr.JavascriptCanOpenWindows,attr.JavascriptCanAccessClipboard,
                   attr.LocalContentCanAccessFileUrls,attr.LocalContentCanAccessRemoteUrls):
        page.settings().setAttribute(option,False)
    script=QWebEngineScript()
    script.setName('CutCat public music details')
    script.setInjectionPoint(QWebEngineScript.InjectionPoint.DocumentCreation)
    script.setWorldId(QWebEngineScript.ScriptWorldId.MainWorld)
    script.setRunsOnSubFrames(False)
    script.setSourceCode(_MUSIC)
    page.scripts().insert(script)
    state={'done':False,'code':1}

    def finish(code):
        if not state['done']:
            state.update(done=True,code=code)
            app.quit()

    def receive(value):
        if state['done'] or not isinstance(value,str) or not 0<len(value)<=32000:
            return
        try:
            obj=json.loads(value)
            if public_track(obj,identity) is None:
                return
            data=value.encode('utf8')
            finish(0 if len(data)<=65536 and _respond(data) else 1)
        except AudioImportError:
            finish(3)
        except (OSError,ValueError,TypeError):
            finish(1)

    timer=QTimer(page)
    timer.timeout.connect(lambda:page.runJavaScript('window.__cutcatPublicTrack || ""',receive))
    timer.start(250)
    QTimer.singleShot(41000,lambda:finish(1))
    page.load(QUrl('https://www.douyin.com'+path))
    app.exec()
    timer.stop()
    page.deleteLater()
    app.processEvents()
    return state['code']


def main(argv=None):
    args=sys.argv[1:] if argv is None else argv
    if len(args)!=1 or not _ID.fullmatch(args[0]):
        return 2
    try:
        return _render(args[0])
    except ImportError:
        return 4
    except Exception:
        return 1


if __name__=='__main__':
    raise SystemExit(main())
