import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from resolution_information import image_views,position_size


class ResolutionControls(unittest.TestCase):
    def test_constant_image_has_identical_high_and_upsampled_pixels(self):
        z=image_views(Image.new('RGB',(600,450),(97,111,123)))
        torch.testing.assert_close(z['real448'],z['up448'],atol=0,rtol=0)
        self.assertEqual(tuple(z['native'].shape),(3,224,224))

    def test_high_frequency_control_removes_available_details(self):
        grid=np.indices((1024,1024)).sum(0)//3%2*255
        im=Image.fromarray(np.repeat(grid[:,:,None],3,axis=2).astype(np.uint8))
        z=image_views(im)
        self.assertGreater(float((z['real448']-z['up448']).abs().max()),.1)

    def test_positions_restore_on_exception_and_cls_is_unchanged(self):
        obj=SimpleNamespace(positional_embedding=torch.nn.Parameter(torch.randn(197,768)))
        original=obj.positional_embedding
        with self.assertRaises(ValueError):
            with position_size(obj,448):
                self.assertEqual(tuple(obj.positional_embedding.shape),(785,768))
                torch.testing.assert_close(obj.positional_embedding[0],original[0],atol=0,rtol=0)
                raise ValueError('expected')
        self.assertIs(obj.positional_embedding,original)
        with position_size(obj,224):self.assertIs(obj.positional_embedding,original)


if __name__=='__main__':unittest.main()
