from lumen.proxy_media import ProxyMediaStore


def test_proxy_registry_binds_to_source_identity(tmp_path):
    source = tmp_path / 'source.mp4'; proxy = tmp_path / 'source.proxy.mp4'
    source.write_bytes(b'original'); proxy.write_bytes(b'proxy')
    store = ProxyMediaStore(tmp_path / 'proxies')
    record = store.register(source, proxy, width=640, height=360)
    assert record.codec == 'h264'
    assert store.resolve(source) == proxy
    source.write_bytes(b'changed')
    assert store.resolve(source) is None


def test_proxy_registry_survives_reload_and_forget(tmp_path):
    source = tmp_path / 'source.mp4'; proxy = tmp_path / 'source.proxy.mp4'
    source.write_bytes(b'original'); proxy.write_bytes(b'proxy')
    root = tmp_path / 'proxies'
    ProxyMediaStore(root).register(source, proxy, width=320, height=180, codec='h264')
    reloaded = ProxyMediaStore(root)
    assert len(reloaded.records()) == 1 and reloaded.resolve(source) == proxy
    reloaded.forget(source)
    assert reloaded.resolve(source) is None

