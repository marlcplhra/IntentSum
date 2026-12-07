"""Whole-row safety, full-screen differencing, and cache policy contracts."""
from copy import deepcopy
from dataclasses import replace
import unittest

from action_delta_v2_context import compress_trajectory as render_v2
from action_delta_v3_context import compress_trajectory
from action_delta_v3_font import FontSettings
from test_action_delta import cell, obs, action, count


class FontFilterTests(unittest.TestCase):
    def normal(self):
        return [cell(0,'Heading',y=.1), cell(1,'Normal',y=.2), cell(2,'Body',y=.3)]

    def build(self, observations, actions=(), mode='all', budget=4096):
        return compress_trajectory(observations, actions, count,
                                   font_settings=FontSettings(mode=mode), token_budget=budget)

    def test_small_row_is_deleted_atomically_but_mixed_size_row_kept(self):
        cells = self.normal()+[cell(3,'small left text that can be omitted',y=.6,h=.01),
                               cell(4,'small right text that can be omitted',x=.4,y=.6,h=.01),
                               cell(5,'Big',y=.75,h=.03),
                               cell(6,'tiny side note',x=.4,y=.77,h=.01)]
        result = self.build([obs('o0',0,cells)])
        self.assertNotIn('small left',result['input_prompt'])
        self.assertNotIn('small right',result['input_prompt'])
        self.assertIn('Big',result['input_prompt'])
        self.assertIn('tiny side note',result['input_prompt'])
        dropped = [r for r in result['font_filter']['rows'] if r['decision']=='drop']
        self.assertEqual(len(dropped),1)
        self.assertEqual(dropped[0]['cell_ids'],[3,4])
        self.assertEqual(result['stats']['font_filtered_lines'],1)

    def test_added_small_fragment_beside_unchanged_big_text_survives(self):
        before = self.normal()+[cell(3,'Big',y=.6,h=.04)]
        after = deepcopy(before)+[cell(4,'tiny new',x=.4,y=.63,h=.01)]
        after += [cell(5+i,f'New normal {i}',y=.7+i*.06) for i in range(3)]
        result = self.build([obs('o0',0,before),obs('o1',1,after)],
                            [action('wait',0,'o0','o1')])
        event = result['selected_events'][0]
        self.assertEqual(event['page_kind'],'same')
        self.assertIn('tiny new',result['input_prompt'])
        audit = next(r for r in result['font_filter']['rows'] if r['text']=='tiny new')
        self.assertEqual(audit['whole_row_cell_ids'],[3,4])
        self.assertAlmostEqual(audit['line_height'],.04)

    def test_filter_does_not_change_matching_page_decisions_or_raw_cells(self):
        tiny = 'tiny irrelevant text ' * 8
        screens = [obs('o0',0,self.normal()+[cell(3,tiny,y=.7,h=.01)]),
                   obs('o1',1,self.normal()+[cell(3,tiny,y=.7,h=.01)])]
        snapshot = deepcopy(screens)
        actions = [action('wait',0,'o0','o1')]
        filtered = self.build(screens,actions)
        full = render_v2(screens,actions,count)
        self.assertEqual(screens,snapshot)
        for key in ('matches','page_kind','reason','target'):
            self.assertEqual(filtered['selected_events'][0][key],full['selected_events'][0][key])
        self.assertNotIn('tiny irrelevant text',filtered['input_prompt'])
        self.assertTrue(filtered['input_prompt'].endswith('no new text.'))

    def test_future_target_is_protected_in_earlier_matched_screen(self):
        screens = [obs(f'o{i}',i,self.normal()+[cell(3,'tiny target',y=.7,h=.01)]) for i in range(2)]
        actions = [action('wait',0,'o0','o1'), action('click',1,'o1',None,(.15,.705))]
        result = self.build(screens,actions)
        initial = [r for r in result['font_filter']['rows'] if r['section']==0 and r['cell_ids']==[3]][0]
        self.assertEqual(initial['decision'],'keep')
        self.assertIn('action_target_row',initial['protected_reasons'])

    def test_numeric_keypad_does_not_inflate_text_reference(self):
        cells = self.normal()+[cell(3,'Celsius',y=.4,h=.03),cell(4,'Kelvin',y=.45,h=.03)]
        cells += [cell(5+i,str(i),y=.5+i*.05,h=.07) for i in range(9)]
        result = self.build([obs('o0',0,cells)])
        self.assertAlmostEqual(result['font_filter']['screen_references']['o0']['height'],.03)
        self.assertIn('Celsius',result['input_prompt'])
        self.assertIn('Kelvin',result['input_prompt'])

    def test_short_updates_values_multiline_and_missing_geometry_are_retained(self):
        before = self.normal()
        after = before+[cell(3,'Confirmed',y=.6,h=.005),cell(4,'4 selected',y=.7,h=.005)]
        result = self.build([obs('o0',0,before),obs('o1',1,after)], [action('wait',0,'o0','o1')])
        self.assertIn('Confirmed',result['input_prompt'])
        self.assertIn('4 selected',result['input_prompt'])
        cells = before+[cell(3,'first\nsecond',y=.6,h=.005),replace(cell(4,'unknown height',y=.8),line_height=0)]
        result = self.build([obs('o0',0,cells)])
        for value in ('first','second','unknown height'):
            self.assertIn(value,result['input_prompt'])

    def test_budget_trigger_and_off_mode_preserve_short_inputs_exactly(self):
        small = 'small text ' * 10
        screens = [obs('o0',0,self.normal()+[cell(3,small,y=.6,h=.005)])]
        full = render_v2(screens,[],count)
        for mode,budget in [('off',1),('over_budget',4096),('over_budget',None)]:
            result = self.build(screens,mode=mode,budget=budget)
            self.assertEqual(result['input_prompt'],full['input_prompt'])
            self.assertFalse(result['font_filter']['enabled'])
        result = self.build(screens,mode='over_budget',budget=1)
        self.assertTrue(result['font_filter']['enabled'])
        self.assertNotIn('"small text',result['input_prompt'])
        self.assertIn('SMALL_TEXT_OMITTED',result['input_prompt'])

    def test_no_information_is_deleted_when_omission_marker_costs_more(self):
        screens = [obs('o0',0,self.normal()+[cell(3,'x',y=.7,h=.005)])]
        full = render_v2(screens,[],count)
        result = self.build(screens)
        self.assertEqual(result['input_prompt'],full['input_prompt'])
        self.assertEqual(result['stats']['font_filtered_lines'],0)
        self.assertTrue(result['font_filter']['reverted_no_token_saving'])

    def test_short_title_continuation_is_preserved_despite_noisy_ocr_heights(self):
        cells = self.normal()+[cell(3,'Machining and Surface',y=.6,h=.02),
                               cell(4,'Finishing are Converging',y=.625,h=.03)]
        result = self.build([obs('o0',0,cells)])
        row = next(r for r in result['font_filter']['rows'] if r['cell_ids']==[3])
        self.assertEqual(row['decision'],'keep')
        self.assertIn('short_text_block',row['protected_reasons'])

    def test_invalid_thresholds_are_rejected(self):
        for alpha in (0,-.1,1.1,float('nan')):
            with self.assertRaises(ValueError):
                FontSettings(alpha=alpha)


if __name__=='__main__':
    unittest.main()
