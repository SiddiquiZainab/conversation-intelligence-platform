import os
from typing import List, Optional

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload


# If modifying these scopes, delete the file token.json.
SCOPES = ["https://www.googleapis.com/auth/drive.file"]


class DriveUploader:
    """
    Uploads transcript files from the transcripts folder to Google Drive.
    Uses OAuth2 credentials stored in the credentials folder.
    """

    def __init__(
        self,
        credentials_dir: str = "credentials",
        token_file: str = "token.json",
        credentials_file: str = "credentials.json",
    ):
        self.credentials_dir = credentials_dir
        self.token_file = os.path.join(credentials_dir, token_file)
        self.credentials_file = os.path.join(credentials_dir, credentials_file)
        self.service = None

    def authenticate(self) -> None:
        """
        Authenticate with Google Drive using OAuth2.
        Creates token.json if it doesn't exist.
        """
        creds = None
        if os.path.exists(self.token_file):
            creds = Credentials.from_authorized_user_file(self.token_file, SCOPES)

        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                flow = InstalledAppFlow.from_client_secrets_file(
                    self.credentials_file, SCOPES
                )
                creds = flow.run_local_server(port=0)

            os.makedirs(self.credentials_dir, exist_ok=True)
            with open(self.token_file, "w") as token:
                token.write(creds.to_json())

        self.service = build("drive", "v3", credentials=creds)

    def _get_transcript_files(self, transcripts_dir: str) -> List[str]:
        """
        Get all .txt files from the transcripts directory.
        """
        if not os.path.isdir(transcripts_dir):
            return []

        files = [
            f for f in os.listdir(transcripts_dir)
            if f.endswith(".txt")
        ]
        files.sort()
        return [os.path.join(transcripts_dir, f) for f in files]

    def upload_file(
        self,
        file_path: str,
        folder_id: Optional[str] = None,
        mime_type: str = "text/plain",
    ) -> Optional[str]:
        """
        Upload a single file to Google Drive.
        Returns the file ID if successful, None otherwise.
        """
        if not self.service:
            self.authenticate()

        file_name = os.path.basename(file_path)
        file_metadata = {"name": file_name}

        if folder_id:
            file_metadata["parents"] = [folder_id]

        media = MediaFileUpload(
            file_path,
            mimetype=mime_type,
            resumable=True,
        )

        try:
            uploaded_file = (
                self.service.files()
                .create(body=file_metadata, media_body=media, fields="id")
                .execute()
            )
            return uploaded_file.get("id")
        except Exception as e:
            print(f"Error uploading {file_name}: {e}")
            return None

    def update_file(
        self,
        file_id: str,
        file_path: str,
        mime_type: str = "text/plain",
    ) -> Optional[str]:
        """
        Replace the contents of an existing Drive file in place.
        Returns the file ID if successful, None otherwise.
        """
        if not self.service:
            self.authenticate()

        media = MediaFileUpload(
            file_path,
            mimetype=mime_type,
            resumable=True,
        )

        try:
            updated_file = (
                self.service.files()
                .update(fileId=file_id, media_body=media, fields="id")
                .execute()
            )
            return updated_file.get("id")
        except Exception as e:
            print(f"Error updating {os.path.basename(file_path)}: {e}")
            return None

    def upload_or_update(
        self,
        file_path: str,
        file_id: Optional[str] = None,
        folder_id: Optional[str] = None,
        mime_type: str = "text/plain",
    ) -> Optional[str]:
        """
        Push a file to Drive, overwriting it if we already know its ID.

        This is what keeps a session transcript that is re-uploaded after
        every chunk as a single revised Drive file instead of a new file each
        time. If the known ID is stale (file trashed or deleted by hand) the
        update fails and a fresh upload is made instead.
        """
        if file_id:
            updated_id = self.update_file(file_id, file_path, mime_type=mime_type)
            if updated_id:
                return updated_id
            print("Update failed; re-creating the file on Drive.")

        return self.upload_file(file_path, folder_id=folder_id, mime_type=mime_type)

    def get_or_create_folder(self, folder_name: str) -> Optional[str]:
        """
        Return the ID of folder_name, creating it if it does not exist.

        Note the drive.file scope only exposes files and folders this app
        created, so a same-named folder made in the Drive UI is invisible here
        and a separate app-owned folder will be created.
        """
        folder_id = self.find_folder_by_name(folder_name)
        if folder_id:
            return folder_id
        return self.create_folder(folder_name)

    def upload_transcripts(
        self,
        transcripts_dir: str = "transcripts",
        folder_id: Optional[str] = None,
    ) -> List[str]:
        """
        Upload all transcript files from the transcripts directory to Google Drive.
        Returns a list of uploaded file IDs.
        """
        if not self.service:
            self.authenticate()

        transcript_files = self._get_transcript_files(transcripts_dir)
        uploaded_ids = []

        print(f"Found {len(transcript_files)} transcript(s) to upload...")

        for file_path in transcript_files:
            file_name = os.path.basename(file_path)
            print(f"Uploading {file_name}...")
            file_id = self.upload_file(file_path, folder_id=folder_id)
            if file_id:
                uploaded_ids.append(file_id)
                print(f"  -> Uploaded successfully (ID: {file_id})")
            else:
                print(f"  -> Failed to upload {file_name}")

        return uploaded_ids

    def find_folder_by_name(self, folder_name: str) -> Optional[str]:
        """
        Find a Google Drive folder by name.
        Returns the folder ID if found, None otherwise.
        """
        if not self.service:
            self.authenticate()

        query = (
            f"name = '{folder_name}' and "
            f"mimeType = 'application/vnd.google-apps.folder' and "
            f"trashed = false"
        )

        try:
            results = (
                self.service.files()
                .list(q=query, spaces="drive", fields="files(id, name)")
                .execute()
            )
            files = results.get("files", [])
            if files:
                return files[0]["id"]
            return None
        except Exception as e:
            print(f"Error finding folder: {e}")
            return None

    def create_folder(self, folder_name: str) -> Optional[str]:
        """
        Create a new folder in Google Drive.
        Returns the folder ID if successful, None otherwise.
        """
        if not self.service:
            self.authenticate()

        file_metadata = {
            "name": folder_name,
            "mimeType": "application/vnd.google-apps.folder",
        }

        try:
            folder = (
                self.service.files()
                .create(body=file_metadata, fields="id")
                .execute()
            )
            return folder.get("id")
        except Exception as e:
            print(f"Error creating folder: {e}")
            return None
