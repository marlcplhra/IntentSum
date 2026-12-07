"""Keyboard preprocessing regressions: geometry, raw confidence, and provenance."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evidence_context import OCRCell, Observation, build_layout_blocks, compress_evidence
from evidence_data import _read_ocr_cells
from keyboard_filter import filter_keyboard_cells


def cell(i, text, box, confidence=1.):
    return OCRCell(i, text, box, confidence)


def keyboard(top=.68, left=0., width=1., confidence=1.):
    cells = []
    for r, (text, offset) in enumerate([('QWERTYUIOP', .015), ('ASDFGHJKL', .065), ('ZXCVBNM', .165)]):
        for index, char in enumerate(text):
            x = left + (offset + index * .097) * width
            y = top + r * .065
            cells.append(cell(len(cells), char, (x,y,x+.065*width,y+.032),confidence))
    cells.append(cell(len(cells),'?123',(left+.02*width,top+.195,left+.14*width,top+.225)))
    return cells


class KeyboardFilterTests(unittest.TestCase):
    def test_individual_keys_and_toolbar_removed_but_content_kept(self):
        keys=keyboard()
        keys.append(cell(100,'GIF',(.32,.625,.4,.65)))
        content=[cell(101,'Description',(.1,.18,.5,.21)),cell(102,'Done',(.8,.075,.95,.1))]
        kept,report=filter_keyboard_cells(content+keys)
        self.assertEqual(kept,content)
        self.assertEqual(report['removed_count'],len(keys))
        self.assertEqual({s['row'] for s in report['seeds']},{0,1,2})

    def test_shuffled_ocr_order_does_not_leak_into_output_order(self):
        content=[cell(102,'second',(.1,.2,.4,.23)),cell(101,'first',(.1,.1,.4,.13))]
        kept,_=filter_keyboard_cells(list(reversed(keyboard()))+content)
        self.assertEqual([c.id for c in kept],[102,101])

    def test_merged_letter_runs_and_digit_decorations(self):
        cells=[cell(0,'Q1 W2 E3 R4 T5 Y6 U7 I8 O9 P0',(.02,.68,.98,.72)),
               cell(1,'ASDFGHJKL',(.07,.75,.92,.79)),
               cell(2,'ZXCVBNM',(.17,.82,.84,.86)),cell(3,'?123',(.02,.89,.15,.92))]
        kept,report=filter_keyboard_cells(cells)
        self.assertFalse(kept)
        self.assertEqual(report['removed_count'],4)

    def test_one_missing_letter_and_spurious_backspace_x(self):
        cells=[c for c in keyboard() if c.text!='O']
        cells.append(cell(100,'X',(.9,.81,.96,.85)))
        kept,report=filter_keyboard_cells(cells)
        self.assertFalse(kept)
        self.assertTrue(report['detected'])

    def test_noisy_top_row_is_removed_using_lower_keyboard_rows(self):
        cells=[c for c in keyboard() if c.bbox[1]>.7 or c.text in {'R','Y','U','P'}]
        kept,report=filter_keyboard_cells(cells)
        self.assertFalse(kept)
        self.assertEqual({s['row'] for s in report['seeds']},{1,2})

    def test_partial_merged_qwer_asdf_is_sufficient(self):
        cells=[cell(0,'Q W E R',(.05,.68,.45,.72)),cell(1,'A S D F',(.1,.75,.5,.79))]
        kept,_=filter_keyboard_cells(cells)
        self.assertFalse(kept)

    def test_isolated_wide_qwer_only_removes_its_own_cells(self):
        a=cell(0,'QWER',(.05,.7,.45,.74));b=cell(1,'Keep this text',(.1,.81,.8,.84))
        kept,report=filter_keyboard_cells([a,b])
        self.assertEqual(kept,[b])
        self.assertEqual(report['regions'],[])

    def test_normal_body_and_small_qwer_or_query_are_preserved(self):
        cells=[cell(0,'Please type QWERTY',(.05,.7,.9,.73)),
               cell(1,'QWER',(.1,.76,.23,.79)),cell(2,'qwerty',(.1,.83,.5,.86))]
        kept,report=filter_keyboard_cells(cells)
        self.assertEqual(kept,cells)
        self.assertFalse(report['detected'])

    def test_same_query_directly_above_keyboard_survives(self):
        query=cell(100,'qwerty',(.1,.615,.5,.645))
        kept,_=filter_keyboard_cells([query]+keyboard())
        self.assertEqual(kept,[query])

    def test_alphabetic_table_and_numeric_keypad_are_not_qwerty(self):
        cells=[cell(r*8+i,c,(.05+i*.1,.65+r*.06,.11+i*.1,.68+r*.06))
               for r,text in enumerate(['ABCDEFGH','IJKLMNOP','QRSTUVWX']) for i,c in enumerate(text)]
        cells += [cell(100+i,str(i),(.1+i*.08,.9,.15+i*.08,.93)) for i in range(9)]
        kept,report=filter_keyboard_cells(cells)
        self.assertEqual(kept,cells)
        self.assertFalse(report['detected'])

    def test_upper_screen_keyboard_tutorial_is_preserved(self):
        cells=keyboard(top=.15)
        kept,_=filter_keyboard_cells(cells)
        self.assertEqual(kept,cells)

    def test_floating_keyboard_keeps_outside_columns_and_footer(self):
        outside=cell(100,'Outside',(.01,.58,.18,.61))
        footer=cell(101,'Important footer',(.1,.94,.9,.97))
        kept,_=filter_keyboard_cells([outside]+keyboard(top=.50,left=.25,width=.5)+[footer])
        self.assertEqual(kept,[outside,footer])

    def test_low_confidence_letters_still_detect_high_confidence_mode_key(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'ocr.json';keys=keyboard(confidence=.3)
            keys.append(cell(100,'Typed content',(.05,.5,.8,.54)))
            payload={'rec_texts':[c.text for c in keys], 'rec_scores':[c.confidence for c in keys],
                     'rec_polys':[[[c.bbox[0]*432,c.bbox[1]*960], [c.bbox[2]*432,c.bbox[1]*960],
                                   [c.bbox[2]*432,c.bbox[3]*960], [c.bbox[0]*432,c.bbox[3]*960]] for c in keys]}
            path.write_text(json.dumps(payload))
            before,_,_=_read_ocr_cells(path,432,960,.8,False,False)
            after,_,report=_read_ocr_cells(path,432,960,.8,False,True)
            self.assertIn('?123',[c.text for c in before])
            self.assertEqual([c.text for c in after],['Typed content'])
            self.assertEqual(report['removed_above_threshold'],1)
            self.assertEqual(json.loads(path.read_text()),payload)

    def test_filter_precedes_layout_and_preserves_input_observation(self):
        obs=Observation('o0',0,0,[cell(100,'Content',(.1,.2,.6,.24))]+keyboard())
        original=list(obs.cells)
        def checked(observation,*args,**kwargs):
            self.assertEqual([c.text for c in observation.cells],['Content'])
            return build_layout_blocks(observation,*args,**kwargs)
        with patch('evidence_context.build_layout_blocks',side_effect=checked):
            result=compress_evidence([obs],[],lambda s:len(s.split())+1,100)
        self.assertEqual(obs.cells,original)
        self.assertGreater(result['stats']['keyboard_cells_removed'],0)
        self.assertEqual(result['ocr_preprocessing']['keyboard_filter'][0]['observation_id'],'o0')
        self.assertEqual(result['selected_pages'][0]['selected_blocks'][0]['cell_ids'],[100])

    def test_empty_cells(self):
        kept,report=filter_keyboard_cells([])
        self.assertEqual(kept,[])
        self.assertFalse(report['detected'])

    def test_raw_coordinates_work_at_different_screenshot_sizes(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'ocr.json'
            raw=[cell(100,'Query',(.05,.55,.8,.59))]+keyboard()
            for width,height in [(270,600),(432,960),(1080,2400),(1440,3120)]:
                with self.subTest(width=width,height=height):
                    path.write_text(json.dumps({
                        'rec_texts':[c.text for c in raw],'rec_scores':[c.confidence for c in raw],
                        'rec_polys':[[[c.bbox[0]*width,c.bbox[1]*height],
                                      [c.bbox[2]*width,c.bbox[1]*height],
                                      [c.bbox[2]*width,c.bbox[3]*height],
                                      [c.bbox[0]*width,c.bbox[3]*height]] for c in raw],
                    }))
                    kept,_,report=_read_ocr_cells(path,width,height,.8,False,True)
                    self.assertEqual([c.text for c in kept],['Query'])
                    self.assertEqual(report['removed_count'],len(raw)-1)


if __name__=='__main__':unittest.main()
