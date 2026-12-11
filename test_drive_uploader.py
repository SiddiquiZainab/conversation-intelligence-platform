import os

from founder_transcriber.drive_uploader import DriveUploader


def main():
    uploader = DriveUploader(
        credentials_dir="founder_transcriber/credentials",
        token_file="token.json",
        credentials_file="credentials.json",
    )

    # Optional: upload into a specific Drive folder
    folder_id = uploader.find_folder_by_name("Transcripts")
    if not folder_id:
        print("Folder 'Transcripts' not found, creating it...")
        folder_id = uploader.create_folder("Transcripts")

    print("Uploading transcripts...")
    uploaded_ids = uploader.upload_transcripts(
        transcripts_dir="founder_transcriber/transcripts",
        folder_id=folder_id,
    )

    print(f"\nUploaded {len(uploaded_ids)} file(s).")
    for file_id in uploaded_ids:
        print(f" - https://drive.google.com/file/d/{file_id}/view")


if __name__ == "__main__":
    main()