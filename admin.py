from flask import redirect, render_template, url_for
from flask_admin import Admin, AdminIndexView
from flask_admin.contrib.sqla import ModelView
from flask_login import current_user, login_required

class AdminIndexView(AdminIndexView):
    def is_accessible(self):
        return current_user.is_authenticated and current_user.is_admin

def create_admin(app, db, User, Session, Query, Feedback):
    # Flask-Admin Initialization
    admin = Admin(app, name='AskBinti Admin Panel', index_view=AdminIndexView())

    # Register Admin Views (Only Feedback)
    admin.add_view(ModelView(Feedback, db.session, name='User Feedback'))

    return admin

# Custom admin route for feedback dashboard
def setup_admin_routes(app, db, Session, Feedback):
    @app.route('/admin/feedback')
    @login_required
    def admin_feedback():
        if not current_user.is_admin:
            return redirect(url_for('index'))
        feedbacks = Feedback.query.all()
        return render_template('admin_feedback.html', feedbacks=feedbacks)
