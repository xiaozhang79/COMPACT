class VideoDecodeError(RuntimeError):
    pass


def process_video_or_skip(video_file, data_args):
    from decord import DECORDError
    from llava.utils import process_video_with_decord

    try:
        return process_video_with_decord(video_file, data_args)
    except (DECORDError, OSError, ValueError, ZeroDivisionError) as error:
        raise VideoDecodeError(f"{video_file}: {error}") from error
