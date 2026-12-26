"""V5 document and cut-family regression tests."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from shardelix.reconstruction.common import Fragment,render
from shardelix.reconstruction.strips.ordering import _border_cost,chain,is_documentlike,solve_document_strips
from shardelix.reconstruction.generator import CUTS,generate
from shardelix.reconstruction.cli import solve_external_document

class DocumentTests(unittest.TestCase):
    def test_documentlike_accepts_color_accented_white_paper(self):
        rng=np.random.default_rng(11)
        page=np.full((120,160,4),255,np.uint8)
        # Colored figure/heading occupies ~20% while paper remains neutral white.
        page[10:34,10:150,:3]=np.array([25,95,210],np.uint8)
        self.assertTrue(is_documentlike([Fragment("doc",page)]))
        texture=rng.integers(0,256,(120,160,4),dtype=np.uint8);texture[:,:,3]=255
        self.assertFalse(is_documentlike([Fragment("tex",texture)]))
    def test_border_cost_rotations_keeps_prior_when_margin_flipped(self):
        # Left margin strip flipped 180 deg puts both blank edges on the right.
        s0=np.full((40,12),0.2,np.float32);s0[:,-5:]=0.0
        s1=np.full((40,12),0.2,np.float32)
        s2=np.full((40,12),0.2,np.float32);s2[:,-5:]=0.0
        l_old,r_old=_border_cost([s0,s1,s2],8.0,rotations=False,depth=5)
        l_new,r_new=_border_cost([s0,s1,s2],8.0,rotations=True,depth=5)
        self.assertTrue(np.all(l_old==0))
        self.assertGreater(float(l_new.min()),0.0)
        self.assertEqual(float(r_new[0]),0.0)
    def test_rotated_color_document_with_asymmetric_margin_recovers_order(self):
        rng=np.random.default_rng(19)
        page=np.full((180,180,4),255,np.uint8)
        # Smooth, non-repeating colored strokes (~18% ink) on white paper with narrow 3px left margin and blank right margin.
        field=gaussian_filter(rng.random((180,180)),(1.2,2.4))
        ink=field>np.percentile(field,76)
        hue=gaussian_filter(rng.random((180,180,3)),(4.0,4.0,0.0))
        colors=np.clip(20+160*(hue-hue.min())/max(1e-6,hue.max()-hue.min()),0,190).astype(np.uint8)
        page[ink,:3]=colors[ink]
        for y in range(0,180,18):
            page[y:y+5,:,:3]=255
        page[:,:3,:3]=255;page[:,168:,:3]=255
        strips=[page[:,i*18:(i+1)*18].copy() for i in range(10)]
        perm=rng.permutation(len(strips))
        pieces=[Fragment(f"s{i}",np.rot90(strips[i],-int(rng.integers(0,4))).copy()) for i in perm]
        self.assertTrue(is_documentlike(pieces))
        poses,_=solve_document_strips(pieces,rotations=True)
        pred=[k for k in sorted(poses,key=lambda k:poses[k].x)]
        truth=[f"s{i}" for i in range(10)]
        self.assertIn(pred,(truth,truth[::-1]))
    def test_removed_cut_families(self):
        self.assertEqual(set(CUTS),{"grid","strips","horizontal-strips","jagged","wavy","jigsaw","random"})
        with tempfile.TemporaryDirectory() as tmp:
            for cut in ("diagonal","voronoi"):
                with self.assertRaises(ValueError):
                    generate(np.zeros((40,40,3),np.uint8),Path(tmp)/cut,4,cut)
    def test_directed_margin_anchors_chain(self):
        m=np.full((6,6),5.);np.fill_diagonal(m,np.inf)
        for i in range(5):m[i,i+1]=.1
        m[5,0]=.001
        l=np.ones(6)*20;r=l.copy();l[0]=0;r[-1]=0
        np.testing.assert_array_equal(chain(m,borders=(l,r)),np.arange(6))
    def test_arbitrary_width_external_blind_render(self):
        rand=np.random.default_rng(7)
        gray=255-((gaussian_filter(rand.random((180,120)),1)>.5)*210).astype(np.uint8)
        gray[:,0]=255;gray[:,-1]=255
        rgb=np.repeat(gray[:,:,None],3,axis=2)
        cuts=[0,19,34,52,73,94,120]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/"pieces";folder.mkdir()
            for i in rand.permutation(len(cuts)-1):
                Image.fromarray(rgb[:,cuts[i]:cuts[i+1]]).save(folder/f"{rand.bytes(10).hex()}.png")
            result=solve_external_document(folder,root/"result")
            self.assertEqual(len(result["poses"]),6)
            self.assertEqual(result["diagnostics"]["render_collision_pixels"],0)
            self.assertEqual(result["diagnostics"]["canvas_width"],120)
            self.assertFalse(result["diagnostics"]["source_reference_used"])
            for name in ("assembly.png","assembly_with_cuts.png","cut_lines.png"):
                self.assertTrue((root/"result"/name).is_file())
    def test_uniform_document_no_crash(self):
        a=np.full((40,10,4),255,np.uint8)
        ps=[Fragment(str(i),a.copy()) for i in range(4)]
        poses,diag=solve_document_strips(ps)
        self.assertEqual(len(poses),4);self.assertEqual(diag["blank_strip_count"],4)
        _,_,collision=render(ps,poses,(40,40));self.assertEqual(collision,0)

if __name__=="__main__": unittest.main()
