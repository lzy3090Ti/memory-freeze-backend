import io
import json
from pathlib import Path
import zipfile
from unittest.mock import patch
from fastapi.testclient import TestClient
from PIL import Image
import pytest
import server


def photo():
    out=io.BytesIO();Image.new('RGB',(64,48),(90,120,160)).save(out,'JPEG');return out.getvalue()


def test_jobs_validate_input_keep_results_and_cancel(tmp_path):
    with patch.object(server,'DATA',tmp_path), patch.object(server,'health',return_value={'ready':True}), patch.object(server.POOL,'submit') as dispatch:
        with TestClient(server.app) as client:
            assert client.post('/jobs',files={'photo':('bad.jpg',b'bad','image/jpeg')}).status_code==415
            assert client.post('/jobs',files={'photo':('ok.jpg',photo(),'image/jpeg')},data={'points':'100'}).status_code==422
            r=client.post('/jobs',files={'photo':('ok.jpg',photo(),'image/jpeg')},data={'points':'60000'})
            assert r.status_code==202
            job_id=r.json()['id'];folder=tmp_path/job_id
            assert Image.open(folder/'photo.jpg').getexif().get_ifd(0x8769)[41989]==30
            assert client.get('/jobs/'+job_id+'/result').status_code==409
            assert client.post('/jobs/'+job_id+'/cancel').json()['status']=='cancelled'
            assert client.get('/jobs/'+'x'*32).status_code==404
            server.update(folder,status='ready',stage='ready',progress=100)
            with zipfile.ZipFile(folder/'scene.zip','w') as archive:archive.writestr('scene.spz',b'test')
            result=client.get('/jobs/'+job_id+'/result')
            assert zipfile.ZipFile(io.BytesIO(result.content)).read('scene.spz')==b'test'
            assert dispatch.call_count==1


def test_missing_model_is_reported(tmp_path):
    with patch.object(server,'MODEL',tmp_path/'absent.pt'), patch.object(server,'DATA',tmp_path/'test-jobs'):
        assert server.health()['ready'] is False
        with TestClient(server.app) as client:
            assert client.post('/jobs',files={'photo':('ok.jpg',photo(),'image/jpeg')}).status_code==503


@pytest.mark.parametrize('requested,expected',[(60000,60000),(120000,120000),(180000,400000),(200000,400000),(400000,400000)])
def test_installed_app_presets_dispatch_effective_budget(tmp_path,requested,expected):
    with patch.object(server,'DATA',tmp_path), patch.object(server,'health',return_value={'ready':True}), patch.object(server.POOL,'submit') as dispatch:
        with TestClient(server.app) as client:
            r=client.post('/jobs',files={'photo':('photo.jpg',photo(),'image/jpeg')},data={'points':str(requested)})
            assert r.status_code==202
            state=r.json()
            assert state['points']==expected
            assert json.loads((tmp_path/state['id']/'job.json').read_text())['points']==expected
            dispatch.assert_called_once_with(server.execute,state['id'])


def test_fine_upload_retains_more_source_pixels_without_upscaling(tmp_path):
    large=io.BytesIO();Image.new('RGB',(4000,3000),(90,120,160)).save(large,'JPEG')
    with patch.object(server,'DATA',tmp_path), patch.object(server,'health',return_value={'ready':True}), patch.object(server.POOL,'submit'):
        with TestClient(server.app) as client:
            for budget,blob,size in [(180000,large.getvalue(),(3072,2304)),(120000,large.getvalue(),(2048,1536)),(180000,photo(),(64,48))]:
                response=client.post('/jobs',files={'photo':('photo.jpg',blob,'image/jpeg')},data={'points':str(budget)})
                assert response.status_code==202
                with Image.open(tmp_path/response.json()['id']/'photo.jpg') as image:
                    assert image.size==size
