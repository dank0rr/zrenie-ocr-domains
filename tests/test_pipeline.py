import sys,tempfile,unittest,shutil,json,hashlib,io,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from PIL import Image
from common import ROOT,CLASSES,load_data,load_model,predict,extract_features,safe_path
from experiments import evaluate
from download_data import RangeReader,store_image

class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT/'work').mkdir(exist_ok=True)
    def test_saved_model_and_independent_metric_formula(self):
        X,y,s,_=load_data(ROOT/'data');m=load_model(ROOT/'models/final_model.npz');p=predict(X[s['test']],m)
        self.assertEqual(int((p.argmax(1)==y[s['test']]).sum()),34)
        metrics=evaluate(y[s['test']],p)
        self.assertAlmostEqual(metrics['macro_f1'],(24/25+8/9+1+1)/4)
        np.testing.assert_allclose(p.sum(1),1,rtol=0,atol=1e-15)
    def test_unequal_class_metrics(self):
        y=np.array([0,0,1,2,3]);p=np.eye(4)[[0,1,1,2,2]];m=evaluate(y,p)
        self.assertAlmostEqual(m['accuracy'],3/5)
        self.assertAlmostEqual(m['macro_f1'],(.6666666666666666+.6666666666666666+.6666666666666666+0)/4)
        self.assertAlmostEqual(m['balanced_accuracy'],(.5+1+1+0)/4)
    def test_black_image_feature_positions(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'work') as d:
            p=Path(d)/'image.png';Image.new('RGB',(20,10),'black').save(p);v=extract_features(p)
        self.assertEqual(v.shape,(78,));self.assertEqual(v[0],1);self.assertEqual(v[18],1)
        self.assertAlmostEqual(v[71],np.log(2));np.testing.assert_array_equal(v[72:],0)
    def test_invalid_image_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'work') as d:
            p=Path(d)/'bad.png';p.write_bytes(b'not-an-image')
            with self.assertRaises(OSError):extract_features(p)
    def test_manifest_misalignment_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'work') as d:
            for n in ['features.npz','pages.csv']:shutil.copyfile(ROOT/'data'/n,Path(d)/n)
            p=Path(d)/'pages.csv';p.write_text(p.read_text(encoding='utf-8').replace(',train',',test',1),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'misaligned'):load_data(d)
    def test_cross_split_overlap_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'work') as d:
            shutil.copyfile(ROOT/'data/pages.csv',Path(d)/'pages.csv')
            with np.load(ROOT/'data/features.npz') as f:values={k:f[k].copy() for k in f.files}
            values['test'][0]=values['train'][0];np.savez(Path(d)/'features.npz',**values)
            with self.assertRaisesRegex(ValueError,'split indices'):load_data(d)
    def test_invalid_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'work') as d:
            with np.load(ROOT/'models/final_model.npz') as f:values={k:f[k].copy() for k in f.files}
            values['std'][0]=0;np.savez(Path(d)/'bad.npz',**values)
            with self.assertRaisesRegex(ValueError,'numbers'):load_model(Path(d)/'bad.npz')
    def test_traversal_rejected(self):
        with self.assertRaises(ValueError):safe_path(ROOT/'data','../../escape')
    def test_hash_mismatch_rejected_before_write(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'work') as d:
            p=Path(d)/'bad.jpg'
            with self.assertRaises(ValueError):store_image(p,b'bad',64*'0')
            self.assertFalse(p.exists())
    def test_zip_random_access_against_local_bytes(self):
        # Exercise seek/end/read behavior used by zipfile without any network.
        from unittest.mock import patch
        buffer=io.BytesIO()
        with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as z:
            z.writestr('folder/page.png',bytes(range(256))*2048);z.writestr('another.txt',b'hello')
        raw=buffer.getvalue()
        class Response(io.BytesIO):pass
        def fake_request(url,headers=None):
            start,end=map(int,headers['Range'][6:].split('-'));response=Response(raw[start:end+1]);response.status=206
            response.headers={'Content-Range':f'bytes {start}-{end}/{len(raw)}'};return response
        with patch('download_data.request',fake_request):
            with RangeReader('https://example.test/archive.zip') as reader:
                with zipfile.ZipFile(reader) as z:self.assertEqual(z.read('folder/page.png'),bytes(range(256))*2048)
    def test_refuse_full_archive_response(self):
        from unittest.mock import patch
        class Response(io.BytesIO):status=200
        with patch('download_data.request',lambda *args:Response(b'whole archive')):
            with self.assertRaisesRegex(RuntimeError,'range unsupported'):RangeReader('https://example.test/a.zip')

if __name__=='__main__':unittest.main()
