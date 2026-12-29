"""命令行和窗口共用的 OBS 取帧循环。无需网络或显示器。"""
import unittest
from unittest.mock import Mock, call

from obs_live_wind_reader import FrameClock, frames


class FrameStreamTests(unittest.TestCase):
    def test_transient_miss_then_disconnect(self):
        source, reader, image = Mock(), Mock(), object()
        source.dead = False
        source.read.side_effect = [None, image, None]
        stream = frames(source, reader, FrameClock(), lambda delay: False)
        self.assertIsNone(next(stream)[0])
        reader._wind_gone.assert_called_once_with()
        self.assertIs(next(stream)[0], image)
        source.dead = True
        self.assertIsNone(next(stream)[0])
        self.assertEqual(reader._wind_gone.call_count, 2)
        self.assertRaises(StopIteration, next, stream)
        self.assertEqual(source.read.call_args_list, [call(reuse=True)] * 3)
        source.close.assert_called_once_with()

    def test_stop_before_first_read(self):
        source = Mock()
        self.assertEqual(list(frames(source, Mock(), FrameClock(), lambda delay: True)), [])
        source.read.assert_not_called()
        source.close.assert_called_once_with()

    def test_interrupted_read_closes_source(self):
        source = Mock()
        source.read.side_effect = KeyboardInterrupt
        stream = frames(source, Mock(), FrameClock(), lambda delay: False)
        self.assertRaises(KeyboardInterrupt, next, stream)
        source.close.assert_called_once_with()
